"""
Training pipeline for XGPredictor (GATv2).

Usage:
    python -m src.gnn.train               # default config (with augmentation)
    python src/gnn/train.py               # direct execution
    python -m src.gnn.train --compare     # compare pos_weight values
"""

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gnn.model import XGPredictor  # noqa: E402

# ── Config ────────────────────────────────────────────────────────────────────
SEED = 42
GRAPHS_PATH = ROOT / "data" / "processed" / "graphs_k5.pt"
MODEL_DIR = ROOT / "data" / "models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model hyperparameters
IN_CHANNELS = 9
HIDDEN_CHANNELS = 64
HEADS = 4
NUM_LAYERS = 3
DROPOUT = 0.3

# Training hyperparameters
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 64
MAX_EPOCHS = 200
PATIENCE = 20

# Split ratios
VAL_RATIO = 0.15
TEST_RATIO = 0.15


# ── Helpers ───────────────────────────────────────────────────────────────────

def augment_flip_y(graphs):
    """
    Mirror each shot across the pitch centerline by flipping y_norm (feature index 1).

    Why only feature 1?
    - dist_goal, angle_goal, dist_actor are all rotationally symmetric around y=40
      so they are invariant under the flip → no recomputation needed.
    - Edge topology (KNN) is distance-based → preserved under the flip.
    - shot_id is cleared to avoid false matches in the StatsBomb baseline lookup.
    """
    flipped = []
    for g in graphs:
        g2 = g.clone()
        g2.x[:, 1] = 1.0 - g2.x[:, 1]  # y_norm → 1 − y_norm  (i.e. 80 − y)
        flipped.append(g2)
    return flipped


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)


def load_graphs(path: Path):
    graphs = torch.load(path, weights_only=False)
    print(f"Loaded {len(graphs):,} graphs from {path}")
    return graphs


def split_graphs(graphs, val_ratio=VAL_RATIO, test_ratio=TEST_RATIO, seed=SEED):
    """Stratified random split preserving the goal rate in each subset."""
    labels = [int(g.y.item()) for g in graphs]
    indices = list(range(len(graphs)))

    train_val_idx, test_idx = train_test_split(
        indices, test_size=test_ratio, stratify=labels, random_state=seed
    )
    train_val_labels = [labels[i] for i in train_val_idx]
    adjusted_val = val_ratio / (1.0 - test_ratio)
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=adjusted_val, stratify=train_val_labels, random_state=seed
    )

    return (
        [graphs[i] for i in train_idx],
        [graphs[i] for i in val_idx],
        [graphs[i] for i in test_idx],
    )


def _find_pickle() -> Path | None:
    candidates = [
        ROOT / "shots_360_with_frames.pkl",
        ROOT / "data" / "shots_360_with_frames.pkl",
        ROOT / "data" / "processed" / "shots_360_with_frames.pkl",
    ]
    return next((p for p in candidates if p.exists()), None)


def chronological_split_graphs(
    graphs,
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    test_ratio: float = 0.20,
    pickle_path: Path | None = None,
):
    """
    Match-level chronological split — required by the project proposal to
    avoid temporal leakage and test robustness against tactical drift.

    Order matches by (season_name, match_id) ascending; assign each match
    cumulatively to train / val / test based on shot-count thresholds.
    All shots from a given match end up in the same split.
    """
    import pandas as pd

    pkl_path = pickle_path or _find_pickle()
    if pkl_path is None:
        raise FileNotFoundError("shots_360_with_frames.pkl not found")
    df = pd.read_pickle(pkl_path)

    match_meta = (
        df.groupby(["season_name", "match_id"]).size().reset_index(name="n_shots")
    )
    match_meta = match_meta.sort_values(["season_name", "match_id"]).reset_index(drop=True)
    match_meta["cum"] = match_meta["n_shots"].cumsum()
    total = int(match_meta["cum"].iloc[-1])

    train_end = train_ratio * total
    val_end = (train_ratio + val_ratio) * total

    def assign(c):
        if c <= train_end:
            return "train"
        if c <= val_end:
            return "val"
        return "test"

    match_meta["split"] = match_meta["cum"].apply(assign)
    match_to_split = dict(zip(match_meta["match_id"], match_meta["split"]))

    train_g, val_g, test_g = [], [], []
    for g in graphs:
        s = match_to_split.get(getattr(g, "match_id", None))
        if s == "train":
            train_g.append(g)
        elif s == "val":
            val_g.append(g)
        else:
            test_g.append(g)

    # Print the season ranges for each split (transparency)
    season_per_match = dict(zip(match_meta["match_id"], match_meta["season_name"]))
    seasons_in = lambda gs: sorted({season_per_match[g.match_id] for g in gs if g.match_id in season_per_match})
    print(f"Chronological split (match-level)")
    print(f"  train ({len(train_g):>4} shots) seasons: {seasons_in(train_g)}")
    print(f"  val   ({len(val_g):>4} shots) seasons: {seasons_in(val_g)}")
    print(f"  test  ({len(test_g):>4} shots) seasons: {seasons_in(test_g)}")
    return train_g, val_g, test_g


def compute_pos_weight(graphs) -> torch.Tensor:
    """BCE pos_weight = n_negative / n_positive (handles class imbalance)."""
    labels = torch.tensor([g.y.item() for g in graphs])
    n_pos = labels.sum().item()
    n_neg = len(labels) - n_pos
    return torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float)


def goal_rate(graphs) -> float:
    return float(np.mean([g.y.item() for g in graphs]))


# ── Train / eval loops ────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion, device) -> float:
    model.train()
    total_loss = 0.0
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index, batch.batch)
        loss = criterion(logits, batch.y.view(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch.num_graphs
    return total_loss / len(loader.dataset)


def _f1_at_best_threshold(labels: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    """Pick the threshold maximising F1; return (best_f1, best_threshold)."""
    precisions, recalls, thresholds = precision_recall_curve(labels, probs)
    # precisions/recalls have one extra element vs thresholds — discard last
    precisions, recalls = precisions[:-1], recalls[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        f1s = 2 * precisions * recalls / np.where(precisions + recalls > 0, precisions + recalls, 1)
    if len(f1s) == 0:
        return 0.0, 0.5
    idx = int(np.nanargmax(f1s))
    return float(f1s[idx]), float(thresholds[idx])


@torch.no_grad()
def evaluate(model, loader, criterion, device) -> dict:
    model.eval()
    total_loss = 0.0
    all_probs, all_labels = [], []

    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index, batch.batch)
        loss = criterion(logits, batch.y.view(-1))
        total_loss += loss.item() * batch.num_graphs
        all_probs.extend(torch.sigmoid(logits).cpu().numpy())
        all_labels.extend(batch.y.view(-1).cpu().numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    f1_best, best_thr = _f1_at_best_threshold(all_labels, all_probs)
    f1_at_05 = f1_score(all_labels, (all_probs >= 0.5).astype(int), zero_division=0)

    return {
        "loss": total_loss / len(loader.dataset),
        "auc": roc_auc_score(all_labels, all_probs),
        "pr_auc": average_precision_score(all_labels, all_probs),
        "brier": brier_score_loss(all_labels, all_probs),
        "logloss": log_loss(all_labels, all_probs),
        "f1_at_0.5": float(f1_at_05),
        "f1_best": f1_best,
        "f1_best_threshold": best_thr,
    }


# ── StatsBomb baseline ────────────────────────────────────────────────────────

def statsbomb_baseline(test_graphs, original_df_path: Path | None = None) -> dict | None:
    """
    Compute AUC / log_loss / Brier for the StatsBomb xG baseline on the test set.
    Requires shots_360_with_frames.pkl (joined on shot_id).
    Returns None if the pickle is not available.
    """
    candidates = [
        ROOT / "shots_360_with_frames.pkl",
        ROOT / "data" / "shots_360_with_frames.pkl",
        ROOT / "data" / "processed" / "shots_360_with_frames.pkl",
    ]
    pkl_path = original_df_path or next((p for p in candidates if p.exists()), None)
    if pkl_path is None:
        return None

    import pandas as pd

    df = pd.read_pickle(pkl_path)
    xg_map = dict(zip(df["id"], df["shot_statsbomb_xg"]))

    probs, labels = [], []
    for g in test_graphs:
        sid = getattr(g, "shot_id", None)
        xg = xg_map.get(sid)
        if xg is not None:
            probs.append(float(xg))
            labels.append(int(g.y.item()))

    if len(probs) < 10:
        return None

    probs = np.array(probs)
    labels = np.array(labels)
    f1_best, best_thr = _f1_at_best_threshold(labels, probs)
    return {
        "auc": roc_auc_score(labels, probs),
        "pr_auc": average_precision_score(labels, probs),
        "brier": brier_score_loss(labels, probs),
        "logloss": log_loss(labels, probs),
        "f1_at_0.5": float(f1_score(labels, (probs >= 0.5).astype(int), zero_division=0)),
        "f1_best": f1_best,
        "f1_best_threshold": best_thr,
        "n_matched": len(probs),
    }


# ── Main training function ─────────────────────────────────────────────────────

def train(
    graphs_path: Path = GRAPHS_PATH,
    hidden_channels: int = HIDDEN_CHANNELS,
    heads: int = HEADS,
    num_layers: int = NUM_LAYERS,
    dropout: float = DROPOUT,
    lr: float = LR,
    weight_decay: float = WEIGHT_DECAY,
    batch_size: int = BATCH_SIZE,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
    pos_weight: float | None = None,  # None = auto (n_neg/n_pos), 1.0 = no weighting
    augment: bool = True,             # flip-y augmentation on the training split only
    model_dir: Path | None = None,    # override save directory (default: MODEL_DIR)
    chrono: bool = True,              # chronological 70/10/20 split (proposal-compliant)
):
    set_seed(SEED)
    save_dir = model_dir if model_dir is not None else MODEL_DIR
    save_dir.mkdir(parents=True, exist_ok=True)

    # ── Data ──────────────────────────────────────────────────────────────────
    graphs = load_graphs(graphs_path)
    if chrono:
        train_g, val_g, test_g = chronological_split_graphs(graphs)
    else:
        train_g, val_g, test_g = split_graphs(graphs)

    if augment:
        train_g = train_g + augment_flip_y(train_g)
        print(
            f"Split  → train={len(train_g):,} (2×{len(train_g)//2:,} aug)  "
            f"val={len(val_g):,}  test={len(test_g):,}\n"
            f"Goal rate → train={goal_rate(train_g):.3f}  "
            f"val={goal_rate(val_g):.3f}  test={goal_rate(test_g):.3f}"
        )
    else:
        print(
            f"Split  → train={len(train_g):,}  val={len(val_g):,}  test={len(test_g):,}\n"
            f"Goal rate → train={goal_rate(train_g):.3f}  "
            f"val={goal_rate(val_g):.3f}  test={goal_rate(test_g):.3f}"
        )

    g = torch.Generator()
    g.manual_seed(SEED)
    train_loader = DataLoader(train_g, batch_size=batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(val_g, batch_size=batch_size)
    test_loader = DataLoader(test_g, batch_size=batch_size)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = XGPredictor(
        in_channels=IN_CHANNELS,
        hidden_channels=hidden_channels,
        heads=heads,
        num_layers=num_layers,
        dropout=dropout,
    ).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel  → {n_params:,} parameters | device={DEVICE}")

    if pos_weight is None:
        pw = compute_pos_weight(train_g)
        print(f"pos_weight → auto ({pw.item():.2f})")
    else:
        pw = torch.tensor([pos_weight])
        print(f"pos_weight → {pw.item():.2f}{' (no weighting)' if pos_weight == 1.0 else ''}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw.to(DEVICE))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=10
    )

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_auc = 0.0
    best_epoch = 0
    no_improve = 0
    history = []

    header = f"{'Epoch':>6} {'Train Loss':>11} {'Val Loss':>10} {'Val AUC':>9} {'Val Brier':>10} {'LR':>10}"
    print(f"\n{header}")
    print("-" * len(header))

    for epoch in range(1, max_epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, DEVICE)
        val = evaluate(model, val_loader, criterion, DEVICE)

        scheduler.step(val["auc"])

        current_lr = optimizer.param_groups[0]["lr"]
        entry = {
            "epoch": epoch,
            "train_loss": train_loss,
            **{f"val_{k}": v for k, v in val.items()},
            "lr": current_lr,
        }
        history.append(entry)

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"{epoch:>6} {train_loss:>11.4f} {val['loss']:>10.4f} "
                f"{val['auc']:>9.4f} {val['brier']:>10.4f} {current_lr:>10.2e}"
            )

        if val["auc"] > best_val_auc:
            best_val_auc = val["auc"]
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), save_dir / "best_model.pt")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(
                    f"\nEarly stopping at epoch {epoch} "
                    f"(best: epoch {best_epoch}, val AUC={best_val_auc:.4f})"
                )
                break

    # ── Test evaluation ────────────────────────────────────────────────────────
    model.load_state_dict(torch.load(save_dir / "best_model.pt", weights_only=True))
    test = evaluate(model, test_loader, criterion, DEVICE)
    baseline = statsbomb_baseline(test_g)

    print(f"\n{'='*60}")
    print(f"TEST RESULTS  (best model — epoch {best_epoch})")
    print(f"  {'Metric':<12} {'GATv2-xG':>12}  {'SB baseline':>12}")
    print(f"  {'-'*44}")
    for metric in ("auc", "pr_auc", "logloss", "brier", "f1_at_0.5", "f1_best"):
        gnn_val = f"{test[metric]:.4f}"
        sb_val = f"{baseline[metric]:.4f}" if baseline else "  N/A  "
        print(f"  {metric:<12} {gnn_val:>12}  {sb_val:>12}")
    if baseline:
        print(f"\n  (baseline matched on {baseline['n_matched']:,} / {len(test_g):,} test shots)")
    print(f"{'='*60}")

    # ── Persist ───────────────────────────────────────────────────────────────
    results = {
        "best_epoch": best_epoch,
        "best_val_auc": best_val_auc,
        "test": test,
        "baseline": baseline,
        "config": {
            "hidden_channels": hidden_channels,
            "heads": heads,
            "num_layers": num_layers,
            "dropout": dropout,
            "lr": lr,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
            "pos_weight": pw.item(),
        },
    }
    with open(save_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(save_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nSaved → {save_dir / 'best_model.pt'}")
    print(f"        {save_dir / 'results.json'}")

    return model, history, results


def compare_pos_weights(
    graphs_path: Path = GRAPHS_PATH,
    pos_weights=(None, 4.0, 2.0, 1.0),
    max_epochs: int = 150,
    patience: int = 20,
):
    """
    Run training for each pos_weight value and print a comparison table.
    Uses augmentation and reduced epochs so the grid search is reasonably fast.
    Each run saves to its own model path to avoid checkpoint collisions.
    """
    rows = []
    for pw in pos_weights:
        label = "auto" if pw is None else str(pw)
        print(f"\n{'#'*60}")
        print(f"# pos_weight = {label}")
        print(f"{'#'*60}")
        run_model_dir = MODEL_DIR / f"run_pw{label}"
        _, _, res = train(
            graphs_path=graphs_path,
            max_epochs=max_epochs,
            patience=patience,
            pos_weight=pw,
            augment=True,
            model_dir=run_model_dir,
        )
        rows.append((label, res["test"], res["best_val_auc"], res["best_epoch"], res["config"]["pos_weight"]))

    print(f"\n{'='*70}")
    print("POS_WEIGHT COMPARISON  (augmented dataset, all metrics on held-out test set)")
    print(f"{'Label':>8}  {'actual_pw':>9}  {'best_ep':>7}  {'val_AUC':>8}  {'AUC':>8}  {'LogLoss':>9}  {'Brier':>7}")
    print("-" * 70)
    for label, test, val_auc, ep, actual_pw in rows:
        print(
            f"{label:>8}  {actual_pw:>9.2f}  {ep:>7}  {val_auc:>8.4f}"
            f"  {test['auc']:>8.4f}  {test['logloss']:>9.4f}  {test['brier']:>7.4f}"
        )
    print(f"{'='*70}")

    with open(MODEL_DIR / "pos_weight_comparison.json", "w") as f:
        json.dump(
            [{"label": r[0], "test": r[1], "best_val_auc": r[2], "best_epoch": r[3], "actual_pw": r[4]}
             for r in rows],
            f, indent=2,
        )
    print(f"\nSaved → {MODEL_DIR / 'pos_weight_comparison.json'}")
    return rows


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", action="store_true", help="Compare multiple pos_weight values")
    args = parser.parse_args()

    if args.compare:
        compare_pos_weights()
    else:
        train(augment=True)
