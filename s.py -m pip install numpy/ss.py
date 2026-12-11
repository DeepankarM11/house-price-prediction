"""
Step 3b — Unsupervised / anomaly detection (does NOT use the labels).

Why bother, when the supervised model scores better? Because in a real bank:
  * labels arrive weeks late (a chargeback takes 30-90 days),
  * a brand-new attack pattern has zero labels by definition,
  * and most institutions have far fewer confirmed fraud cases than this.

So anomaly detection is the safety net that flags "this doesn't look like
anything this customer normally does", with no prior example of the attack.

Models (all fitted on TRAINING-PERIOD LEGITIMATE transactions only — this is
one-class / semi-supervised learning, which is how it's actually deployed):
  1. Isolation Forest        — isolates outliers with random splits; fast, the
                               industry default
  2. Local Outlier Factor    — density-based; flags points in sparse regions
  3. Autoencoder             — neural net compresses then rebuilds the row;
                               a high reconstruction error means "I have never
                               seen a pattern like this". Implemented with
                               sklearn's MLPRegressor so no TensorFlow needed.
  4. Mahalanobis distance    — statistical baseline, distance from the mean of
                               the normal distribution
  5. Rule-based baseline     — the hand-written rules a bank starts with; your
                               ML must beat this or it isn't worth deploying.

Labels are used ONLY at evaluation time, to measure how well each method did.
"""


from __future__ import annotations

import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.covariance import EmpiricalCovariance

from features import get_matrix
from train_supervised import time_split, ALERT_BUDGET
import evaluate as ev


# --------------------------------------------------------------------------- #
def rule_baseline(df: pd.DataFrame) -> np.ndarray:
    """The classic hand-written rule engine, as a score from 0-6."""
    s = np.zeros(len(df))
    s += 2.0 * (df["amt_ratio_to_hist_mean"].fillna(1) > 5)
    s += 1.0 * (df["cust_txn_count_1h"].fillna(0) >= 4)
    s += 1.0 * (df["dist_from_usual_km"].fillna(0) > 500)
    s += 1.0 * (df["is_new_device"] == 1)
    s += 0.5 * (df["is_night"] == 1)
    s += 0.5 * (df["is_high_risk_category"] == 1)
    return s.values


# --------------------------------------------------------------------------- #
def fit_autoencoder(X_train_scaled: np.ndarray, seed: int = 42) -> MLPRegressor:
    """A bottleneck MLP trained to reproduce its own input (34 -> 12 -> 34)."""
    ae = MLPRegressor(
        hidden_layer_sizes=(24, 10, 24),
        activation="relu",
        solver="adam",
        learning_rate_init=1e-3,
        max_iter=60,
        batch_size=512,
        early_stopping=True,
        n_iter_no_change=6,
        random_state=seed,
    )
    ae.fit(X_train_scaled, X_train_scaled)
    return ae


def reconstruction_error(ae: MLPRegressor, X: np.ndarray) -> np.ndarray:
    recon = ae.predict(X)
    return np.mean((X - recon) ** 2, axis=1)


# --------------------------------------------------------------------------- #
def main(feature_csv="data/transactions_features.csv"):
    df = pd.read_csv(feature_csv, parse_dates=["timestamp"])
    train, test, cut = time_split(df)

    # ONE-CLASS SETUP: fit only on transactions believed legitimate
    train_legit = train[train.is_fraud == 0]
    X_tr, _, cols = get_matrix(train_legit)
    X_te, y_te, _ = get_matrix(test)

    print(f"Fitting on {len(X_tr):,} legitimate training transactions (labels unused)")
    print(f"Scoring  {len(X_te):,} test transactions ({int(y_te.sum())} fraud)\n")

    # Heavy-tailed features (amounts, distances) hurt distance-based methods,
    # so map everything to a normal distribution first.
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=42)
    Xtr_q = qt.fit_transform(X_tr)
    Xte_q = qt.transform(X_te)

    scaler = StandardScaler().fit(Xtr_q)
    Xtr_s, Xte_s = scaler.transform(Xtr_q), scaler.transform(Xte_q)

    score_map, rows = {}, []

    # ---- 1. Isolation Forest --------------------------------------------- #
    print("Isolation Forest ...")
    iso = IsolationForest(n_estimators=300, contamination=0.01,
                          max_samples=256, random_state=42, n_jobs=-1).fit(Xtr_s)
    score_map["IsolationForest"] = -iso.score_samples(Xte_s)   # higher = more anomalous

    # ---- 2. Local Outlier Factor (novelty mode) --------------------------- #
    print("Local Outlier Factor ...")
    sub = np.random.default_rng(0).choice(len(Xtr_s), size=min(25_000, len(Xtr_s)), replace=False)
    lof = LocalOutlierFactor(n_neighbors=25, novelty=True, n_jobs=-1).fit(Xtr_s[sub])
    score_map["LocalOutlierFactor"] = -lof.score_samples(Xte_s)

    # ---- 3. Autoencoder ---------------------------------------------------- #
    print("Autoencoder (reconstruction error) ...")
    ae = fit_autoencoder(Xtr_s)
    score_map["Autoencoder"] = reconstruction_error(ae, Xte_s)

    # ---- 4. Mahalanobis distance ------------------------------------------ #
    print("Mahalanobis distance ...")
    cov = EmpiricalCovariance().fit(Xtr_s)
    score_map["Mahalanobis"] = cov.mahalanobis(Xte_s)

    # ---- 5. Rule baseline -------------------------------------------------- #
    score_map["RuleBaseline"] = rule_baseline(test)

    for name, sc in score_map.items():
        rows.append(ev.evaluate_model(name, y_te, sc,
                                      amounts=test["amount"].values, budget=ALERT_BUDGET))

    table = ev.results_table(rows).sort_values("pr_auc", ascending=False)
    print("\n=== Unsupervised results (labels used for scoring only) ===")
    print(table.to_string())

    best = table.index[0]
    print(f"\nBest unsupervised method by PR-AUC: {best}")

    os.makedirs("models", exist_ok=True)
    joblib.dump({"quantile": qt, "scaler": scaler, "iso": iso, "autoencoder": ae,
                 "columns": cols}, "models/unsupervised_model.joblib")
    table.to_csv("reports/unsupervised_results.csv")
    ev.plot_curves(score_map, y_te, "unsupervised_pr_roc.png")

    _, by_type = ev.plot_recall_by_fraud_type(test, score_map[best], ALERT_BUDGET,
                                              "unsupervised_recall_by_type.png")
    print("\nDetection rate by fraud pattern:")
    print(by_type.round(3).to_string())

    return table, score_map, test, y_te


if __name__ == "__main__":
    main()