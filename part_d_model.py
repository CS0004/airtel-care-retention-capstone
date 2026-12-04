"""Part D: churn model, leakage check, model comparison, imbalance handling and a threshold chosen in rupees.

Run from the repository root (after part_b_reconcile.py):  python part_d_model.py
Reads outputs/subscriber_features.csv in file order (by subscriber_id); every random choice uses 42.
"""
import json
import os
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d",
           "avg_resolution_hours", "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]
CANDIDATES = NUMERIC + CATEGORICAL
LEAKS = ["retention_offer_declined", "cancellation_reason"]
TARGET = "churned"

# outreach economics (INR)
CONTACT_COST = 500
SAVE_RATE = 0.35
RETAINED_VALUE = 4800
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(13)]   # 0.10, 0.15, ..., 0.70


def cv():
    return StratifiedKFold(5, shuffle=True, random_state=SEED)


def pipe(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def load():
    df = pd.read_csv("outputs/subscriber_features.csv", keep_default_na=True)
    df[["tickets_90d", "high_priority_tickets"]] = df[["tickets_90d", "high_priority_tickets"]].fillna(0)
    df["cancellation_reason"] = df["cancellation_reason"].fillna("").astype(str)
    return df


def encode(df, cols):
    return pd.get_dummies(df[cols], columns=CATEGORICAL, drop_first=True).astype(float)


def net_value(tp, fp, cost=CONTACT_COST):
    return tp * SAVE_RATE * RETAINED_VALUE - (tp + fp) * cost


# ---------------------------------------------------------------- Task 2: leakage
def leakage_scan(df):
    rows = []
    scan = df.copy()
    scan["avg_resolution_hours"] = scan["avg_resolution_hours"].fillna(scan["avg_resolution_hours"].median())
    scan["cancellation_reason"] = (scan["cancellation_reason"].str.strip() != "").astype(int)
    for c in NUMERIC + LEAKS:
        a = roc_auc_score(scan[TARGET], scan[c])
        auc = max(a, 1 - a)
        rows.append((c, round(auc, 4), auc >= 0.90))
    return pd.DataFrame(rows, columns=["feature", "single_feature_auc", "flagged"])


def leakage_models(df, train_idx, test_idx, y):
    leak = df.copy()
    leak["cancellation_reason"] = (leak["cancellation_reason"].str.strip() != "").astype(int)
    rows = []
    for variant, cols in [("clean", CANDIDATES), ("with_leaks", CANDIDATES + LEAKS)]:
        X = encode(leak, cols)
        model = pipe(LogisticRegression(max_iter=1000, random_state=SEED))
        model.fit(X.loc[train_idx], y.loc[train_idx])
        auc = roc_auc_score(y.loc[test_idx], model.predict_proba(X.loc[test_idx])[:, 1])
        coef = np.abs(model[-1].coef_[0])
        order = np.argsort(-coef)
        rows.append((variant, round(auc, 4), round(float(coef[order[0]]), 4), round(float(np.median(coef[order[1:]])), 4)))
    return pd.DataFrame(rows, columns=["variant", "test_auc", "largest_abs_coefficient", "median_abs_other_coefficients"])


# ---------------------------------------------------------------- Task 3: model families
def model_zoo():
    return {
        "lr": LogisticRegression(max_iter=1000, random_state=SEED),
        "knn_k3": KNeighborsClassifier(n_neighbors=3),
        "knn_k5": KNeighborsClassifier(n_neighbors=5),
        "knn_k7": KNeighborsClassifier(n_neighbors=7),
        "knn_k9": KNeighborsClassifier(n_neighbors=9),
        "knn_k11": KNeighborsClassifier(n_neighbors=11),
        "knn_k7_manhattan": KNeighborsClassifier(n_neighbors=7, p=1),
        "dt_entropy": DecisionTreeClassifier(criterion="entropy", random_state=SEED),
        "dt_gini": DecisionTreeClassifier(criterion="gini", random_state=SEED),
        "dt_entropy_d4": DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED),
        "rf_10": RandomForestClassifier(n_estimators=10, random_state=SEED),
        "rf_20": RandomForestClassifier(n_estimators=20, random_state=SEED),
        "rf_50": RandomForestClassifier(n_estimators=50, random_state=SEED),
        "rf_100": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "gb_lr0.1": GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=SEED),
        "gb_lr0.5": GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=SEED),
    }


def model_comparison(X_train, y_train):
    rows = []
    for name, model in model_zoo().items():
        r = cross_validate(pipe(model), X_train, y_train, cv=cv(), scoring=["f1", "roc_auc", "accuracy"],
                           return_train_score=True)
        auc_m, auc_s = r["test_roc_auc"].mean(), r["test_roc_auc"].std(ddof=1)
        rows.append({"model": name,
                     "cv_f1_mean": r["test_f1"].mean(), "cv_f1_std": r["test_f1"].std(ddof=1),
                     "cv_auc_mean": auc_m, "cv_auc_std": auc_s,
                     "cv_auc_low": auc_m - 2 * auc_s, "cv_auc_high": auc_m + 2 * auc_s,
                     "cv_accuracy_mean": r["test_accuracy"].mean(),
                     "train_accuracy_mean": r["train_accuracy"].mean(),
                     "fit_seconds_mean": r["fit_time"].mean()})
    return pd.DataFrame(rows).round(4)


# ---------------------------------------------------------------- Task 4: imbalance
def scores(y_true, prob, cut=0.5):
    pred = (prob >= cut).astype(int)
    return {"accuracy": accuracy_score(y_true, pred), "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred), "f1": f1_score(y_true, pred), "roc_auc": roc_auc_score(y_true, prob)}


def imbalance(X_train, y_train, X_test, y_test):
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(X_train)
    Xtr, Xte = prep.transform(X_train), prep.transform(X_test)
    rows, money = [], []
    lr = LogisticRegression(max_iter=1000, random_state=SEED).fit(Xtr, y_train)
    lrb = LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced").fit(Xtr, y_train)
    Xs, ys = SMOTE(random_state=SEED).fit_resample(Xtr, y_train)          # training rows only
    lrs = LogisticRegression(max_iter=1000, random_state=SEED).fit(Xs, ys)
    for name, model in [("none", lr), ("class_weight_balanced", lrb), ("smote", lrs)]:
        prob = model.predict_proba(Xte)[:, 1]
        rows.append({"strategy": name, **scores(y_test, prob)})
        pred, y = prob >= 0.5, y_test.to_numpy()
        tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
        money.append({"strategy": name, "cutoff": 0.5, "contacted": tp + fp, "tp": tp, "fp": fp,
                      "net_value_inr": round(net_value(tp, fp), 2)})
    # extra file (not in the brief's column list): the same three strategies valued in rupees
    pd.DataFrame(money).to_csv("outputs/imbalance_net_value.csv", index=False)
    return pd.DataFrame(rows).round(4), len(ys), int(ys.sum())


# ---------------------------------------------------------------- Task 5: threshold by money
def threshold_table(y_test, prob, cost=CONTACT_COST):
    rows = []
    y = y_test.to_numpy()
    for t in THRESHOLDS:
        contact = prob >= t
        tp = int((contact & (y == 1)).sum())
        fp = int((contact & (y == 0)).sum())
        fn = int((~contact & (y == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"threshold": t, "tp": tp, "fp": fp, "fn": fn, "precision": round(precision, 4),
                     "recall": round(recall, 4), "f1": round(f1, 4), "net_value_inr": round(net_value(tp, fp, cost), 2)})
    return pd.DataFrame(rows)


def main():
    os.makedirs("outputs", exist_ok=True)
    df = load()
    X = encode(df, CANDIDATES)
    y = df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

    # Task 1: split and lazy baseline
    lazy = np.zeros(len(y_test), dtype=int)
    split = {"train_rows": len(X_train), "test_rows": len(X_test), "train_churners": int(y_train.sum()),
             "test_churners": int(y_test.sum()), "lazy_accuracy": round(accuracy_score(y_test, lazy), 4),
             "lazy_recall": recall_score(y_test, lazy, zero_division=0)}

    # Task 2: leakage
    leakage_scan(df).to_csv("outputs/leakage_scan.csv", index=False)
    leakage_models(df, X_train.index, X_test.index, y).to_csv("outputs/leakage_model_comparison.csv", index=False)
    # extra file: how often each leak column is "on" among churners and non-churners (cited in README D-1)
    has_reason = (df["cancellation_reason"].str.strip() != "").astype(int)
    pd.DataFrame([("retention_offer_declined", df.loc[y == 1, "retention_offer_declined"].mean(),
                   df.loc[y == 0, "retention_offer_declined"].mean()),
                  ("cancellation_reason_present", has_reason[y == 1].mean(), has_reason[y == 0].mean())],
                 columns=["column", "rate_churned", "rate_not_churned"]).round(4).to_csv(
        "outputs/leak_rates.csv", index=False)

    # Task 3: model families (clean features only from here on)
    model_comparison(X_train, y_train).to_csv("outputs/model_comparison.csv", index=False)

    # Task 4: imbalance
    imb, smote_rows, smote_churners = imbalance(X_train, y_train, X_test, y_test)
    imb.to_csv("outputs/imbalance_comparison.csv", index=False)
    split.update({"smote_train_rows": smote_rows, "smote_train_churners": smote_churners})
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(split, f, indent=2)

    # Task 5: threshold chosen in rupees
    lr = pipe(LogisticRegression(max_iter=1000, random_state=SEED)).fit(X_train, y_train)
    prob = lr.predict_proba(X_test)[:, 1]
    table = threshold_table(y_test, prob)
    table.to_csv("outputs/threshold_table.csv", index=False)
    best = table.loc[table["net_value_inr"].idxmax()]
    f1_best = table.sort_values(["f1", "threshold"], ascending=[False, True]).iloc[0]
    doubled = threshold_table(y_test, prob, cost=2 * CONTACT_COST)
    doubled_best = doubled.loc[doubled["net_value_inr"].idxmax()]
    sensitivity = table[["threshold", "tp", "fp"]].copy()
    sensitivity["net_value_inr_cost_500"] = table["net_value_inr"]
    sensitivity["net_value_inr_cost_1000"] = doubled["net_value_inr"]
    sensitivity.to_csv("outputs/threshold_cost_sensitivity.csv", index=False)
    chosen = {"threshold": float(best["threshold"]), "net_value_inr": float(best["net_value_inr"]),
              "f1_optimal_threshold": float(f1_best["threshold"]),
              "net_value_at_f1_optimal_inr": float(f1_best["net_value_inr"]),
              "f1_at_f1_optimal": float(f1_best["f1"]),
              "doubled_cost_inr": 2 * CONTACT_COST,
              "doubled_cost_best_threshold": float(doubled_best["threshold"]),
              "doubled_cost_best_net_value_inr": float(doubled_best["net_value_inr"]),
              "doubled_cost_net_value_at_chosen_threshold_inr":
                  float(doubled.loc[doubled["threshold"] == best["threshold"], "net_value_inr"].iloc[0])}
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen, f, indent=2)
    T = chosen["threshold"]

    # Task 6: coefficients and out-of-fold scores for everyone
    pd.DataFrame({"feature": X.columns, "coefficient": np.round(lr[-1].coef_[0], 4)}).to_csv(
        "outputs/lr_coefficients.csv", index=False)
    oof = cross_val_predict(pipe(LogisticRegression(max_iter=1000, random_state=SEED)), X, y, cv=cv(),
                            method="predict_proba")[:, 1]
    p = np.round(oof, 4)
    band = np.where(p >= T, "High", np.where(p >= T / 2, "Medium", "Low"))
    scores_df = pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": p, "risk_band": band})
    scores_df.to_csv("outputs/churn_scores.csv", index=False)
    summary = {"oof_roc_auc": round(roc_auc_score(y, oof), 4), "threshold": T,
               "rows_per_band": {b: int((band == b).sum()) for b in ["High", "Medium", "Low"]},
               "churn_rate_per_band": {b: round(float(y[band == b].mean()), 4) for b in ["High", "Medium", "Low"]}}
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    for name in ["split_and_baseline.json", "leakage_scan.csv", "leakage_model_comparison.csv", "model_comparison.csv",
                 "imbalance_comparison.csv", "threshold_table.csv", "chosen_threshold.json", "lr_coefficients.csv",
                 "churn_scores_summary.json", "threshold_cost_sensitivity.csv"]:
        print("--", name)
        print(open("outputs/" + name, encoding="utf-8").read())


if __name__ == "__main__":
    t0 = time.time()
    main()
    print("done in %.1f s" % (time.time() - t0))
