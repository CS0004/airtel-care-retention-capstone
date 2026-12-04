"""Part A, Tasks 3-6: audit, validate, clean and measure the imputation choice.

Run from the repository root:  python part_a_clean.py
Writes data/clean/{subscribers,tickets,monthly_usage}.csv and outputs/{audit_report.csv,
validation_report.csv, rejected_rows.csv, clean_log.json, imputation_experiment.csv, ingest_report.json}.
"""
import hashlib
import json
import os
import random
import re

import numpy as np
import pandas as pd

from part_a_ingest import fetch_clean_tickets
from schema_check import SCHEMA, validate_record

RAW = "data/raw_subscribers.csv"
MISSING_TOKENS = {"", "NA", "null", "None"}
CLEAN_COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
              "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date", "cancellation_reason",
              "retention_offer_declined", "churned", "tenure_months_imputed", "monthly_charges_inr_imputed",
              "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid"]


def read_raw():
    return pd.read_csv(RAW, dtype=str, keep_default_na=False)


def read_plans():
    return pd.read_csv("data/plans.csv", dtype={"plan_id": str})


def missing_mask(s):
    return s.str.strip().isin(MISSING_TOKENS)


# ---------------------------------------------------------------- audit (Task 3)
def audit(raw, plans):
    num = lambda c: pd.to_numeric(raw[c].where(~missing_mask(raw[c])), errors="coerce")
    tenure, charges, total = num("tenure_months"), num("monthly_charges_inr"), num("total_billed_inr")
    no_exact = raw.drop_duplicates()
    valid_t = tenure.between(1, 72)
    valid_c = charges > 0
    mism = valid_t & valid_c & (total != tenure * charges)
    signup = pd.to_datetime(raw["signup_date"], errors="coerce")
    pid = raw["plan_id"].str.strip()
    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", int(raw.duplicated().sum())),
        ("key_duplicate_rows_after_exact", int(no_exact["subscriber_id"].duplicated().sum())),
        ("missing_tenure_months", int(missing_mask(raw["tenure_months"]).sum())),
        ("missing_monthly_charges_inr", int(missing_mask(raw["monthly_charges_inr"]).sum())),
        ("missing_support_calls_30d", int(missing_mask(raw["support_calls_30d"]).sum())),
        ("missing_plan_id", int(missing_mask(raw["plan_id"]).sum())),
        ("contract_distinct_raw", int(raw["contract"].nunique())),
        ("city_distinct_raw", int(raw["city"].nunique())),
        ("tenure_out_of_range", int((tenure.notna() & ~valid_t).sum())),
        ("monthly_charges_not_positive", int((charges <= 0).sum())),
        ("billing_total_mismatch", int(mism.sum())),
        ("unparseable_signup_date", int(signup.isna().sum())),
        ("unknown_plan_id", int(((pid != "") & ~pid.isin(plans["plan_id"])).sum())),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


# ---------------------------------------------------------------- validation (Task 4)
def validation_rows(records, stage):
    counts, bad_rows = {}, 0
    for rec in records:
        problems = validate_record(rec, SCHEMA)
        if problems:
            bad_rows += 1
        for p in problems:
            counts[p] = counts.get(p, 0) + 1
    rows = [(stage, f, r, n) for (f, r), n in sorted(counts.items())]
    rows.append((stage, "ALL", "rows_with_any_violation", bad_rows))
    return rows


# ---------------------------------------------------------------- cleaning steps (Task 5)
def step_trim(df):
    df = df.copy()
    for c in df.columns:
        df[c] = df[c].map(lambda v: re.sub(r"\s+", " ", v.strip()))
    return df


def step_missing(df):
    df = df.copy()
    for c in df.columns:
        if c == "cancellation_reason":
            continue
        df[c] = df[c].where(~df[c].isin(MISSING_TOKENS), None)
    return df


def step_normalise(df):
    df = df.copy()
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].map(lambda v: re.sub(r"\D", "", v)[-10:] if v is not None else None)
    con = df["contract"].str.lower().str.replace(" ", "-", regex=False)
    df["contract"] = con.replace({"mnth-to-month": "month-to-month"})
    df["city"] = df["city"].str.title()
    return df


def step_dedupe(df):
    before = len(df)
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    exact = before - len(df)
    df["_pos"] = np.arange(len(df))
    df = df.sort_values(["subscriber_id", "last_updated", "_pos"]).drop_duplicates("subscriber_id", keep="last")
    stale = before - exact - len(df)
    df = df.sort_values("_pos").drop(columns="_pos").reset_index(drop=True)
    return df, exact, stale


def step_reject_plans(df, plans):
    known = set(plans["plan_id"])
    missing = df["plan_id"].isna()
    unknown = ~missing & ~df["plan_id"].isin(known)
    rejected = pd.concat([
        pd.DataFrame({"entity": "subscriber", "record_id": df.loc[missing, "subscriber_id"], "reason": "missing_plan_id"}),
        pd.DataFrame({"entity": "subscriber", "record_id": df.loc[unknown, "subscriber_id"], "reason": "unknown_plan_id"}),
    ], ignore_index=True)
    return df[~missing & ~unknown].reset_index(drop=True), rejected


def step_numeric(df):
    df = df.copy()
    for c in ["tenure_months", "monthly_charges_inr", "support_calls_30d", "total_billed_inr",
              "retention_offer_declined", "churned"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[~df["tenure_months"].between(1, 72), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan
    return df


def step_impute(df):
    df = df.copy()
    for c in ["tenure_months", "monthly_charges_inr", "support_calls_30d"]:
        df[c + "_imputed"] = df[c].isna()
    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_median = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_median)
    return df


def step_dates(df):
    df = df.copy()
    parsed = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed.isna()
    df["signup_date"] = parsed.dt.strftime("%Y-%m-%d").fillna("")
    return df


def step_billing(df):
    df = df.copy()
    evaluated = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    df["billing_mismatch"] = evaluated & (df["total_billed_inr"] != df["tenure_months"] * df["monthly_charges_inr"])
    return df


def step_finalise(df):
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    for c in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[c] = df[c].astype(int)
    if (df["monthly_charges_inr"] % 1 == 0).all():
        df["monthly_charges_inr"] = df["monthly_charges_inr"].astype(int)
    df["cancellation_reason"] = df["cancellation_reason"].fillna("")
    return df[CLEAN_COLS]


def clean_subscribers(raw, plans):
    """The full repeatable cleaning pipeline. Works on copies; never mutates `raw`."""
    df = step_trim(raw)
    df = step_missing(df)
    df = step_normalise(df)
    df, exact, stale = step_dedupe(df)
    df, rejected = step_reject_plans(df, plans)
    df = step_numeric(df)
    df = step_impute(df)
    df = step_dates(df)
    df = step_billing(df)
    out = step_finalise(df)
    log = {"exact_duplicates_dropped": exact, "stale_key_duplicates_dropped": stale,
           "rejected_subscribers": len(rejected),
           "imputed_tenure_months": int(out["tenure_months_imputed"].sum()),
           "imputed_monthly_charges_inr": int(out["monthly_charges_inr_imputed"].sum()),
           "imputed_support_calls_30d": int(out["support_calls_30d_imputed"].sum()),
           "billing_mismatch_flagged": int(out["billing_mismatch"].sum()),
           "signup_date_invalid_flagged": int(out["signup_date_invalid"].sum())}
    return out, rejected, log


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ---------------------------------------------------------------- imputation experiment (Task 6)
def imputation_experiment(clean):
    obs = clean[~clean["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    n = len(obs)
    rng = random.Random(7)
    hidden = rng.sample(range(n), 200)
    mask = np.zeros(n, dtype=bool)
    mask[hidden] = True
    known, test = obs[~mask], obs[mask]
    truth = test["monthly_charges_inr"].astype(float)
    preds = {
        "global_mean": pd.Series(known["monthly_charges_inr"].mean(), index=test.index),
        "global_median": pd.Series(known["monthly_charges_inr"].median(), index=test.index),
        "plan_median": test["plan_id"].map(known.groupby("plan_id")["monthly_charges_inr"].median()),
    }
    return pd.DataFrame([(k, round(float((v - truth).abs().mean()), 2)) for k, v in preds.items()],
                        columns=["strategy", "mae_inr"])


def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data/clean", exist_ok=True)
    raw, plans = read_raw(), read_plans()

    audit(raw, plans).to_csv("outputs/audit_report.csv", index=False)

    # two full runs of the cleaning code; the file hashes must agree
    hashes = []
    for _ in range(2):
        clean, rejected_subs, log = clean_subscribers(read_raw(), plans)
        clean.to_csv("data/clean/subscribers.csv", index=False)
        hashes.append(sha256("data/clean/subscribers.csv"))

    raw_records = raw.to_dict("records")
    clean_records = clean.astype(str).to_dict("records")
    val = validation_rows(raw_records, "raw") + validation_rows(clean_records, "clean")
    pd.DataFrame(val, columns=["stage", "field", "rule", "violations"]).to_csv(
        "outputs/validation_report.csv", index=False)

    # tickets: fetch through the paginated service, keep only known subscribers
    tickets, ingest_report = fetch_clean_tickets()
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(ingest_report, f, indent=2)
    t = pd.DataFrame(tickets)
    keep = t["subscriber_id"].isin(clean["subscriber_id"])
    rej_t = pd.DataFrame({"entity": "ticket", "record_id": t.loc[~keep, "ticket_id"], "reason": "orphan_subscriber"})
    t = t[keep].copy()
    t["created_at"] = pd.to_datetime(t["created_at"], format="%Y-%m-%dT%H:%M:%S").dt.strftime("%Y-%m-%dT%H:%M:%S")
    t = t.sort_values("ticket_id").reset_index(drop=True)
    t.to_csv("data/clean/tickets.csv", index=False)

    u = pd.read_csv("data/monthly_usage.csv", dtype={"subscriber_id": str, "month": str})
    keep_u = u["subscriber_id"].isin(clean["subscriber_id"])
    rej_u = pd.DataFrame({"entity": "monthly_usage",
                          "record_id": u.loc[~keep_u, "subscriber_id"] + "|" + u.loc[~keep_u, "month"],
                          "reason": "orphan_subscriber"})
    u[keep_u].reset_index(drop=True).to_csv("data/clean/monthly_usage.csv", index=False)

    pd.concat([rejected_subs, rej_t, rej_u], ignore_index=True).to_csv("outputs/rejected_rows.csv", index=False)

    log.update({"subscribers_out": len(clean), "tickets_out": len(t), "usage_rows_out": int(keep_u.sum()),
                "rejected_tickets": len(rej_t), "rejected_usage_rows": len(rej_u),
                "sha256_run1": hashes[0], "sha256_run2": hashes[1]})
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    imputation_experiment(clean).to_csv("outputs/imputation_experiment.csv", index=False)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
