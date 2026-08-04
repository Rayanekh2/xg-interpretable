"""
Logistic regression baseline — required by the project proposal:
"demonstrate that a multidimensional spatial representation significantly
reduces prediction error rates compared to classical logistic regressions".

The LR uses the *classical* per-shot features that traditional xG models
rely on, evaluated under the SAME chronological 70/10/20 split as the GNN
so the comparison is fair.

Usage:
    python -m src.gnn.baseline_lr
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gnn.train import (  # noqa: E402
    GRAPHS_PATH,
    MODEL_DIR,
    _f1_at_best_threshold,
    chronological_split_graphs,
    load_graphs,
)
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)


# Per-shot features that a classical xG model would have access to
LR_FEATURES = [
    "x", "y",
    "distance", "angle",
    "keeper_visible", "keeper_dist_to_goal",
]


def _find_pickle() -> Path:
    for p in (
        ROOT / "shots_360_with_frames.pkl",
        ROOT / "data" / "shots_360_with_frames.pkl",
        ROOT / "data" / "processed" / "shots_360_with_frames.pkl",
    ):
        if p.exists():
            return p
    raise FileNotFoundError("shots_360_with_frames.pkl not found")


def _shot_ids_of(graphs):
    return {g.shot_id for g in graphs if getattr(g, "shot_id", None) is not None}


def _metrics(labels: np.ndarray, probs: np.ndarray) -> dict:
    f1_best, best_thr = _f1_at_best_threshold(labels, probs)
    return {
        "auc":      float(roc_auc_score(labels, probs)),
        "pr_auc":   float(average_precision_score(labels, probs)),
        "brier":    float(brier_score_loss(labels, probs)),
        "logloss":  float(log_loss(labels, probs)),
        "f1_at_0.5": float(f1_score(labels, (probs >= 0.5).astype(int), zero_division=0)),
        "f1_best":  f1_best,
        "f1_best_threshold": best_thr,
    }


def main():
    # 1. Load the shots dataframe
    pkl_path = _find_pickle()
    df = pd.read_pickle(pkl_path)

    # Some rows may have missing keeper info — fill with sane defaults
    df["keeper_visible"] = df["keeper_visible"].fillna(False).astype(int)
    if "keeper_dist_to_goal" in df.columns:
        df["keeper_dist_to_goal"] = df["keeper_dist_to_goal"].fillna(0.0)

    # 2. Recover the SAME chronological split used by the GNN
    graphs = load_graphs(GRAPHS_PATH)
    train_g, val_g, test_g = chronological_split_graphs(graphs)
    train_ids = _shot_ids_of(train_g)
    val_ids   = _shot_ids_of(val_g)
    test_ids  = _shot_ids_of(test_g)

    train_df = df[df["id"].isin(train_ids)].copy()
    val_df   = df[df["id"].isin(val_ids)].copy()
    test_df  = df[df["id"].isin(test_ids)].copy()

    print(
        f"\nLR baseline shots — train={len(train_df):,}  "
        f"val={len(val_df):,}  test={len(test_df):,}"
    )
    print(f"Goal rate (test): {train_df['goal'].mean():.3f} "
          f"/ {val_df['goal'].mean():.3f} / {test_df['goal'].mean():.3f}")

    # 3. Train logistic regression on classical features
    X_train = train_df[LR_FEATURES].values
    y_train = train_df["goal"].astype(int).values
    X_val   = val_df[LR_FEATURES].values
    y_val   = val_df["goal"].astype(int).values
    X_test  = test_df[LR_FEATURES].values
    y_test  = test_df["goal"].astype(int).values

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_val_s   = scaler.transform(X_val)
    X_test_s  = scaler.transform(X_test)

    lr = LogisticRegression(max_iter=1000, class_weight=None)
    lr.fit(X_train_s, y_train)
    coefs = dict(zip(LR_FEATURES, lr.coef_.ravel().round(3)))
    print(f"\nLR coefficients (standardised features):\n  {coefs}")
    print(f"  intercept: {lr.intercept_[0]:.3f}")

    probs_val  = lr.predict_proba(X_val_s)[:,  1]
    probs_test = lr.predict_proba(X_test_s)[:, 1]

    val_metrics  = _metrics(y_val,  probs_val)
    test_metrics = _metrics(y_test, probs_test)

    print(f"\n{'='*60}")
    print("LOGISTIC REGRESSION baseline — chronological split")
    print(f"{'='*60}")
    print(f"  {'Metric':<12} {'val':>10}  {'test':>10}")
    print(f"  {'-'*36}")
    for k in ("auc", "pr_auc", "logloss", "brier", "f1_at_0.5", "f1_best"):
        print(f"  {k:<12} {val_metrics[k]:>10.4f}  {test_metrics[k]:>10.4f}")
    print(f"{'='*60}")

    # 4. Persist
    out = {
        "features": LR_FEATURES,
        "coefficients": coefs,
        "intercept": float(lr.intercept_[0]),
        "val": val_metrics,
        "test": test_metrics,
        "n_train": len(train_df),
        "n_val":   len(val_df),
        "n_test":  len(test_df),
    }
    out_path = MODEL_DIR / "baseline_lr.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved → {out_path}")
    return out


if __name__ == "__main__":
    main()
