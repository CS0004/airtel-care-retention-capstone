"""Part B, Tasks 1-2: build data/care.db from Part A's clean files and prove the constraints work.

Run from the repository root:  python build_db.py
Writes outputs/db_counts.csv and outputs/constraint_tests.csv.
"""
import os
import sqlite3

import pandas as pd

DB = "data/care.db"


def connect():
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def none_if_empty(v):
    return None if pd.isna(v) or v == "" else v


def load(con):
    plans = pd.read_csv("data/plans.csv")
    subs = pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str}, keep_default_na=False)
    agents = pd.read_csv("data/agents.csv")
    tickets = pd.read_csv("data/clean/tickets.csv", keep_default_na=False)
    usage = pd.read_csv("data/clean/monthly_usage.csv")

    con.executemany("INSERT INTO plans VALUES (?, ?, ?, ?, ?)",
                    plans[["plan_id", "plan_name", "line", "monthly_price_inr", "data_cap_gb"]]
                    .itertuples(index=False, name=None))
    sub_cols = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
                "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date", "cancellation_reason",
                "retention_offer_declined", "churned"]
    rows = []
    for r in subs[sub_cols].itertuples(index=False):
        r = r._asdict()
        r["autopay"] = 1 if r["autopay"] == "Yes" else 0
        r["signup_date"] = none_if_empty(r["signup_date"])
        r["cancellation_reason"] = none_if_empty(r["cancellation_reason"])
        rows.append(tuple(r[c] for c in sub_cols))
    con.executemany("INSERT INTO subscribers (%s) VALUES (%s)" % (", ".join(sub_cols), ", ".join("?" * len(sub_cols))),
                    rows)
    con.executemany("INSERT INTO agents VALUES (?, ?, ?, ?, ?)",
                    agents[["agent_id", "agent_name", "city", "hours_before", "hours_after"]]
                    .itertuples(index=False, name=None))
    t_cols = ["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority", "city", "agent_id",
              "resolution_hours", "text"]
    t_rows = []
    for r in tickets[t_cols].itertuples(index=False, name=None):
        r = list(r)
        r[8] = None if r[8] == "" else float(r[8])
        t_rows.append(tuple(r))
    con.executemany("INSERT INTO tickets VALUES (%s)" % ", ".join("?" * len(t_cols)), t_rows)
    con.executemany("INSERT INTO monthly_usage VALUES (?, ?, ?)",
                    usage[["subscriber_id", "month", "data_gb"]].itertuples(index=False, name=None))
    con.commit()


SUB_INSERT = ("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
              "monthly_charges_inr, support_calls_30d, autopay, retention_offer_declined, churned) "
              "VALUES (?, ?, ?, 'Delhi', ?, 'one-year', 12, 499, 0, 1, 0, 0)")


def constraint_tests(con):
    existing_phone = con.execute("SELECT phone FROM subscribers WHERE subscriber_id = 'S0002'").fetchone()[0]
    tests = [
        ("fk_unknown_plan", SUB_INSERT, ("S9001", "Test User", "9000000001", "P99")),
        ("pk_duplicate", SUB_INSERT, ("S0001", "Test User", "9000000002", "P01")),
        ("unique_phone", SUB_INSERT, ("S9002", "Test User", existing_phone, "P01")),
        ("not_null_name", SUB_INSERT, ("S9003", None, "9000000003", "P01")),
        ("fk_unknown_subscriber",
         "INSERT INTO tickets VALUES ('T9999', ?, '2026-10-01T10:00:00', 'billing', 'app', 'Low', 'Delhi', 'A01', 5.0, 'test')",
         ("S9999",)),
    ]
    results = []
    for name, sql, params in tests:
        try:
            con.execute(sql, params)
            results.append((name, False, "no error raised"))
        except sqlite3.IntegrityError as exc:
            results.append((name, True, str(exc)))
        finally:
            con.rollback()
    # defaults: leave out country and support_calls_30d, read them back, then roll back
    con.execute("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
                "monthly_charges_inr, autopay, retention_offer_declined, churned) "
                "VALUES ('S9004', 'Test User', '9000000004', 'Delhi', 'P01', 'one-year', 12, 499, 1, 0, 0)")
    country, calls = con.execute(
        "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9004'").fetchone()
    con.rollback()
    results.append(("defaults", False, "country=%s;support_calls_30d=%s" % (country, calls)))
    return pd.DataFrame(results, columns=["test", "raised", "message"])


def counts(con):
    tables = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
    return pd.DataFrame([(t, con.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0]) for t in tables],
                        columns=["table", "rows"])


def main():
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(DB):
        os.remove(DB)
    con = connect()
    con.executescript(open("schema.sql", encoding="utf-8").read())
    load(con)
    before = counts(con)
    tests = constraint_tests(con)
    after = counts(con)
    assert before.equals(after), "a constraint test changed the row counts"
    after.to_csv("outputs/db_counts.csv", index=False)
    tests.to_csv("outputs/constraint_tests.csv", index=False)
    con.close()
    print(after.to_string(index=False))
    print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
