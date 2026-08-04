"""
Temperature Scaling — post-hoc calibration for XGPredictor.

Learns a single scalar T on the validation set such that:
    p_calibrated = sigmoid(logit / T)

T > 1 → softens probabilities toward 0.5 (fixes overconfidence)
T < 1 → sharpens probabilities (rarely needed)

Usage:
    python -m src.gnn.calibrate
    python src/gnn/calibrate.py
"""

import json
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
    roc_auc_score,
)
from torch_geometric.loader import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gnn.model import XGPredictor  # noqa: E402
from gnn.train import (  # noqa: E402
    BATCH_SIZE,
    DEVICE,
    GRAPHS_PATH,
    MODEL_DIR,
    chronological_split_graphs,
    load_graphs,
    split_graphs,
)


# ── Temperature module ────────────────────────────────────────────────────────

class TemperatureScaler(nn.Module):
    """Wraps a trained model and applies temperature scaling to its logits.

    T is parametrized as exp(log_T) to guarantee T > 0 during optimization.
    """

    def __init__(self, model: XGPredictor):
        super().__init__()
        self.model = model
        self.log_temperature = nn.Parameter(torch.zeros(1))  # T = exp(0) = 1.0 initially

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp()

    def forward(self, x, edge_index, batch):
        with torch.no_grad():
            logits = self.model(x, edge_index, batch)
        return logits / self.temperature

    @torch.no_grad()
    def predict_proba(self, x, edge_index, batch):
        return torch.sigmoid(self.forward(x, edge_index, batch))


# ── Helpers ───────────────────────────────────────────────────────────────────

@torch.no_grad()
def collect_logits(model, loader, device):
    """Run the base model and collect raw logits + labels."""
    model.eval()
    all_logits, all_labels = [], []
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index, batch.batch)
        all_logits.append(logits.cpu())
        all_labels.append(batch.y.view(-1).cpu())
    return torch.cat(all_logits), torch.cat(all_labels)


def metrics_from_probs(probs: np.ndarray, labels: np.ndarray) -> dict:
    from gnn.train import _f1_at_best_threshold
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


def print_comparison(before: dict, after: dict, label: str = "Test"):
    print(f"\n{label} metrics")
    print(f"  {'Metric':<12} {'Before':>10}  {'After':>10}  {'Delta':>10}")
    print(f"  {'-'*46}")
    for k in ("auc", "pr_auc", "brier", "logloss", "f1_at_0.5", "f1_best"):
        delta = after[k] - before[k]
        sign = "+" if delta > 0 else ""
        higher_is_better = k in ("auc", "pr_auc", "f1_at_0.5", "f1_best")
        better = "✅" if (higher_is_better and delta > 0) or (not higher_is_better and delta < 0) else (
            "—" if abs(delta) < 1e-6 else "❌"
        )
        print(f"  {k:<12} {before[k]:>10.4f}  {after[k]:>10.4f}  {sign}{delta:>9.4f} {better}")


# ── Main calibration function ─────────────────────────────────────────────────

def calibrate(
    graphs_path: Path = GRAPHS_PATH,
    model_dir: Path = MODEL_DIR,
    batch_size: int = BATCH_SIZE,
    max_iter: int = 200,
    chrono: bool = True,
):
    # ── Load model ────────────────────────────────────────────────────────────
    results_path = model_dir / "results.json"
    if not results_path.exists():
        raise FileNotFoundError(f"results.json not found in {model_dir}. Run train.py first.")

    with open(results_path) as f:
        results = json.load(f)

    cfg = results["config"]
    model = XGPredictor(
        in_channels=9,
        hidden_channels=cfg["hidden_channels"],
        heads=cfg["heads"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
    ).to(DEVICE)
    model.load_state_dict(torch.load(model_dir / "best_model.pt", map_location=DEVICE, weights_only=True))
    model.eval()
    print(f"Model loaded from {model_dir / 'best_model.pt'}")

    # ── Load data — must use the SAME split as training to avoid leakage ─────
    graphs = load_graphs(graphs_path)
    if chrono:
        _, val_g, test_g = chronological_split_graphs(graphs)
    else:
        _, val_g, test_g = split_graphs(graphs)

    val_loader  = DataLoader(val_g,  batch_size=batch_size)
    test_loader = DataLoader(test_g, batch_size=batch_size)

    # ── Collect raw logits ────────────────────────────────────────────────────
    val_logits,  val_labels  = collect_logits(model, val_loader,  DEVICE)
    test_logits, test_labels = collect_logits(model, test_loader, DEVICE)

    val_labels_np  = val_labels.numpy()
    test_labels_np = test_labels.numpy()

    # Metrics before calibration
    before_val  = metrics_from_probs(torch.sigmoid(val_logits).numpy(),  val_labels_np)
    before_test = metrics_from_probs(torch.sigmoid(test_logits).numpy(), test_labels_np)

    # ── Learn temperature on validation set ───────────────────────────────────
    scaler = TemperatureScaler(model).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()

    val_logits_dev = val_logits.to(DEVICE)
    val_labels_dev = val_labels.to(DEVICE)

    optimizer = torch.optim.LBFGS([scaler.log_temperature], lr=0.01, max_iter=max_iter)

    def lbfgs_step():
        optimizer.zero_grad()
        scaled = val_logits_dev / scaler.temperature.clamp(min=1e-3)
        loss = criterion(scaled, val_labels_dev)
        loss.backward()
        return loss

    optimizer.step(lbfgs_step)

    T = scaler.temperature.item()  # exp(log_T), always positive
    print(f"\nLearned temperature T = {T:.4f}")
    if T > 1:
        print("  → Model was overconfident. Probabilities softened. ✅")
    else:
        print("  → Model was underconfident. Probabilities sharpened.")

    # ── Metrics after calibration ─────────────────────────────────────────────
    with torch.no_grad():
        cal_val_probs  = torch.sigmoid(val_logits_dev  / scaler.temperature).cpu().numpy()
        cal_test_probs = torch.sigmoid(test_logits.to(DEVICE) / scaler.temperature).cpu().numpy()

    after_val  = metrics_from_probs(cal_val_probs,  val_labels_np)
    after_test = metrics_from_probs(cal_test_probs, test_labels_np)

    print_comparison(before_val,  after_val,  label="Validation")
    print_comparison(before_test, after_test, label="Test")

    # StatsBomb baseline for reference
    if results.get("baseline"):
        b = results["baseline"]
        print(f"\nStatsBomb baseline (reference)")
        print(f"  auc={b['auc']:.4f}  brier={b['brier']:.4f}  logloss={b['logloss']:.4f}")

    # ── Save ──────────────────────────────────────────────────────────────────
    calibration = {
        "temperature": T,
        "val":  {"before": before_val,  "after": after_val},
        "test": {"before": before_test, "after": after_test},
    }
    cal_path = model_dir / "calibration.json"
    with open(cal_path, "w") as f:
        json.dump(calibration, f, indent=2)

    torch.save({"temperature": T}, model_dir / "temperature.pt")

    print(f"\nSaved → {cal_path}")
    print(f"        {model_dir / 'temperature.pt'}")

    return T, calibration


if __name__ == "__main__":
    calibrate()
