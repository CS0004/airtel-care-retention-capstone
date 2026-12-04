"""Part E5: urgency-only versus risk-aware priority queue, wired to Part D's churn scores.

Run from the repository root (after part_e_extract.py and part_d_model.py):  python part_e_queue.py
Writes outputs/priority_queue.csv and outputs/queue_evaluation.json.
"""
import json
import os

import pandas as pd

QUEUE_SIZE = 25
URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
BAND_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def build_queues():
    ext = pd.read_csv("outputs/extraction_results.csv")
    ext = ext[ext["status"] == "accepted"]
    tickets = pd.read_csv("data/clean/tickets.csv", usecols=["ticket_id", "subscriber_id", "created_at"])
    scores = pd.read_csv("outputs/churn_scores.csv")
    df = ext.merge(tickets, on="ticket_id", how="left").merge(scores, on="subscriber_id", how="left")
    df["u"] = df["urgency"].map(URGENCY_ORDER)
    df["b"] = df["risk_band"].map(BAND_ORDER)
    urgency_only = df.sort_values(["u", "created_at", "ticket_id"]).head(QUEUE_SIZE)
    risk_aware = df.sort_values(["u", "b", "created_at", "ticket_id"]).head(QUEUE_SIZE)
    return df, urgency_only, risk_aware


def churn_rate(queue, churn):
    subs = queue["subscriber_id"].unique()
    return len(subs), float(churn.loc[subs].mean())


def main():
    os.makedirs("outputs", exist_ok=True)
    df, urgency_only, risk_aware = build_queues()
    features = pd.read_csv("outputs/subscriber_features.csv", usecols=["subscriber_id", "churned"])
    churn = features.set_index("subscriber_id")["churned"]
    base = float(churn.mean())
    n_u, rate_u = churn_rate(urgency_only, churn)
    n_r, rate_r = churn_rate(risk_aware, churn)

    risk_aware[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].to_csv(
        "outputs/priority_queue.csv", index=False)
    evaluation = {"base_churn_rate": round(base, 4),
                  "urgency_only_distinct_subscribers": n_u, "urgency_only_churn_rate": round(rate_u, 4),
                  "risk_aware_distinct_subscribers": n_r, "risk_aware_churn_rate": round(rate_r, 4),
                  "risk_aware_lift": round(rate_r / base, 2),
                  "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum()),
                  "accepted_tickets_considered": len(df)}
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)
    print(json.dumps(evaluation, indent=2))
    print(open("outputs/priority_queue.csv", encoding="utf-8").read())


if __name__ == "__main__":
    main()
