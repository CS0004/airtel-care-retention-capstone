"""Part C: statistical evidence on Part A's clean tickets and the agents file.

Run from the repository root:  python part_c_stats.py
Writes outputs/descriptives.csv, outliers.csv, sampling.csv, clt.json, hypothesis_tests.csv,
confidence_intervals.csv, error_rates.csv.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
H0_MEAN = 24


def load_closed():
    t = pd.read_csv("data/clean/tickets.csv")
    closed = t[t["resolution_hours"].notna()].reset_index(drop=True)
    closed["created_at"] = pd.to_datetime(closed["created_at"])
    return closed


def descriptives(x):
    rows = [("n", len(x)), ("mean", x.mean()), ("median", x.median()), ("std_sample", x.std(ddof=1)),
            ("std_population", x.std(ddof=0)), ("skew", x.skew()), ("q1", x.quantile(0.25)), ("q3", x.quantile(0.75))]
    return pd.DataFrame([(k, round(float(v), 4)) for k, v in rows], columns=["metric", "value"])


def outliers(x):
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    rows = [("iqr", k, int((x > q3 + k * iqr).sum())) for k in (1.0, 1.5, 3.0)]
    z = (x - x.mean()) / x.std(ddof=0)
    rows.append(("zscore", 3, int((z.abs() > 3).sum())))
    return pd.DataFrame(rows, columns=["method", "parameter", "count"])


def sampling(df):
    pop_mean = df["resolution_hours"].mean()
    pop_share = df["city"].value_counts(normalize=True)
    samples = {
        "srs": df.sample(400, random_state=7),
        "stratified": df.groupby("city", group_keys=False).sample(frac=400 / len(df), random_state=7),
        "convenience": df.sort_values(["city", "ticket_id"]).head(400),
    }
    rows = []
    for name, s in samples.items():
        share = s["city"].value_counts(normalize=True).reindex(pop_share.index, fill_value=0)
        tvd = 0.5 * (share - pop_share).abs().sum()
        rows.append((name, len(s), round(abs(s["resolution_hours"].mean() - pop_mean), 4), round(float(tvd), 4)))
    return pd.DataFrame(rows, columns=["method", "n", "mean_error", "city_tvd"])


def clt(values):
    rng = np.random.default_rng(42)
    means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    sd_means = means.std(ddof=1)
    se = values.std(ddof=0) / np.sqrt(50)
    return {"empirical_sd_of_means": round(float(sd_means), 4), "theoretical_se": round(float(se), 4),
            "ratio": round(float(sd_means / se), 4), "skew_of_means": round(float(pd.Series(means).skew()), 4),
            "skew_of_population": round(float(pd.Series(values).skew()), 4)}


def decision(p):
    return "reject_H0" if p < ALPHA else "fail_to_reject_H0"


def hypothesis_tests(df, agents):
    x = df["resolution_hours"].to_numpy()
    rows = []

    # T1 one-sample t-test against 24 hours
    n = len(x)
    t1 = (x.mean() - H0_MEAN) / (x.std(ddof=1) / np.sqrt(n))
    p1 = 2 * stats.t.sf(abs(t1), n - 1)
    rows.append(("T1", "one-sample t: mean resolution hours = 24", t1, n - 1, p1))

    # T2 weekday vs weekend (Welch standard error, simplified df = n1 + n2 - 2)
    weekday = df["created_at"].dt.day_of_week < 5
    a, b = x[weekday.to_numpy()], x[~weekday.to_numpy()]
    n1, n2 = len(a), len(b)
    t2 = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / n1 + b.var(ddof=1) / n2)
    df2 = n1 + n2 - 2
    p2 = 2 * stats.t.sf(abs(t2), df2)
    rows.append(("T2", "two-sample t: weekday mean = weekend mean", t2, df2, p2))

    # T3 paired t-test on agents before/after training
    d = (agents["hours_before"] - agents["hours_after"]).to_numpy()
    t3 = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    p3 = 2 * stats.t.sf(abs(t3), len(d) - 1)
    rows.append(("T3", "paired t: mean(hours_before - hours_after) = 0", t3, len(d) - 1, p3))

    # T4 one-way ANOVA across the four metros
    metro = df[df["city"].isin(METROS)]
    groups = [metro.loc[metro["city"] == c, "resolution_hours"].to_numpy() for c in METROS]
    f4, p4 = stats.f_oneway(*groups)
    rows.append(("T4", "one-way ANOVA: equal mean resolution hours in 4 metros", f4, len(groups) - 1, p4))

    # T5 chi-square test of independence: city x channel
    table = pd.crosstab(metro["city"], metro["channel"])
    chi2, p5, dof5, _ = stats.chi2_contingency(table)
    rows.append(("T5", "chi-square: channel mix independent of city (4 metros)", chi2, dof5, p5))

    return pd.DataFrame([(tid, desc, round(float(s), 4), int(dfv), float(p), decision(p))
                         for tid, desc, s, dfv, p in rows],
                        columns=["test_id", "description", "statistic", "df", "p_value", "decision"])


def confidence_intervals(df):
    rows = []
    for c in METROS:
        x = df.loc[df["city"] == c, "resolution_hours"]
        n, m, s = len(x), x.mean(), x.std(ddof=1)
        h = stats.t.ppf(0.975, n - 1) * s / np.sqrt(n)
        rows.append((c, n, round(m, 4), round(m - h, 4), round(m + h, 4)))
    return pd.DataFrame(rows, columns=["city", "n", "mean", "ci_low", "ci_high"])


def error_rates(values):
    rows = []
    for true_mean, size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        pop = values - values.mean() + true_mean
        rng = np.random.default_rng(11)
        crit = stats.t.ppf(0.975, size - 1)
        rejections = 0
        for _ in range(2000):
            s = rng.choice(pop, size=size, replace=True)
            t = (s.mean() - H0_MEAN) / (s.std(ddof=1) / np.sqrt(size))
            rejections += abs(t) > crit
        rows.append((true_mean, size, rejections / 2000))
    return pd.DataFrame(rows, columns=["true_mean", "sample_size", "rejection_rate"])


def effect_sizes(df, agents):
    """Plain-language effect sizes behind the test decisions (extra file, cited in README C-1 and C-4)."""
    x = df["resolution_hours"]
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    rows = [("T3", "agents_mean_hours_before", agents["hours_before"].mean()),
            ("T3", "agents_mean_hours_after", agents["hours_after"].mean()),
            ("T3", "mean_difference_hours", (agents["hours_before"] - agents["hours_after"]).mean())]
    metro = df[df["city"].isin(METROS)]
    shares = pd.crosstab(metro["city"], metro["channel"], normalize="index")
    rows += [("T5", "call_share_%s" % c, shares.loc[c, "call"]) for c in METROS]
    rows += [("C4", "iqr_fence_k%s_hours" % k, q3 + k * (q3 - q1)) for k in (1.0, 1.5, 3.0)]
    rows.append(("C4", "zscore3_cutoff_hours", x.mean() + 3 * x.std(ddof=0)))
    rows.append(("C3", "share_over_24h", (x > 24).mean()))
    return pd.DataFrame([(a, b, round(float(v), 4)) for a, b, v in rows], columns=["context", "metric", "value"])


def main():
    os.makedirs("outputs", exist_ok=True)
    df = load_closed()
    x = df["resolution_hours"]
    values = x.to_numpy()
    agents = pd.read_csv("data/agents.csv")

    descriptives(x).to_csv("outputs/descriptives.csv", index=False)
    outliers(x).to_csv("outputs/outliers.csv", index=False)
    sampling(df).to_csv("outputs/sampling.csv", index=False)
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt(values), f, indent=2)
    hypothesis_tests(df, agents).to_csv("outputs/hypothesis_tests.csv", index=False)
    confidence_intervals(df).to_csv("outputs/confidence_intervals.csv", index=False)
    error_rates(values).to_csv("outputs/error_rates.csv", index=False)
    effect_sizes(df, agents).to_csv("outputs/test_effect_sizes.csv", index=False)
    for name in ["descriptives.csv", "outliers.csv", "sampling.csv", "clt.json", "hypothesis_tests.csv",
                 "confidence_intervals.csv", "error_rates.csv", "test_effect_sizes.csv"]:
        print("--", name)
        print(open("outputs/" + name, encoding="utf-8").read())


if __name__ == "__main__":
    main()
