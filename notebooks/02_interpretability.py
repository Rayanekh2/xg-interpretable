# %% [markdown]
# # Phase 2 — Interprétabilité du modèle GNN pour l'xG
# 
# L'objectif de ce notebook est de visualiser les poids d'attention (attention weights) du réseau GATv2. 
# Ces poids nous indiquent quels joueurs (nœuds) le modèle juge les plus importants lorsqu'il évalue la probabilité de but (xG) pour un tir donné.
# C'est la force des graphes : on n'a pas seulement une prédiction, on comprend **pourquoi**.

# %%
import sys
from pathlib import Path

# Ajouter le dossier src au PYTHONPATH pour importer nos modules
ROOT = Path("..").resolve()
sys.path.insert(0, str(ROOT / "src"))

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

from gnn.model import XGPredictor
from gnn.train import chronological_split_graphs, load_graphs
from gnn.graph_features import PITCH_LENGTH, PITCH_WIDTH

# %% [markdown]
# ## 1. Chargement du modèle et des données

# %%
# Parameters (must match the training config)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = ROOT / "data" / "models" / "best_model.pt"
GRAPHS_PATH = ROOT / "data" / "processed" / "graphs_k5.pt"

import json
try:
    with open(ROOT / "data" / "models" / "results.json", "r") as f:
        results = json.load(f)
        config = results.get("config", {})
        hidden_channels = config.get("hidden_channels", 64)
        heads = config.get("heads", 4)
        num_layers = config.get("num_layers", 3)
except FileNotFoundError:
    print("results.json not found. Using default parameters.")
    hidden_channels = 64
    heads = 4
    num_layers = 3

# Load model
model = XGPredictor(
    in_channels=9,
    hidden_channels=hidden_channels,
    heads=heads,
    num_layers=num_layers
).to(DEVICE)

try:
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    model.eval()
    print("Model loaded successfully.")
except FileNotFoundError:
    print(f"WARNING: Model not found at {MODEL_PATH}")

# Load data and retrieve test set (chronological split — proposal-compliant)
try:
    graphs = load_graphs(GRAPHS_PATH)
    _, _, test_graphs = chronological_split_graphs(graphs)
    print(f"{len(test_graphs)} test graphs loaded.")
except FileNotFoundError:
    print(f"WARNING: Graphs not found at {GRAPHS_PATH}")
    test_graphs = []

# %% [markdown]
# ## 2. Outils de visualisation (Terrain et Graphe)

# %%
def draw_pitch(ax, pitch_color='#1a472a', line_color='white'):
    """Draw a StatsBomb pitch (120x80)."""
    ax.set_facecolor(pitch_color)
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 80)
    ax.set_aspect('equal')
    ax.axis('off')

    # Contour
    ax.add_patch(mpatches.Rectangle((0, 0), 120, 80, fill=False, edgecolor=line_color, lw=2))
    # Ligne médiane
    ax.axvline(60, color=line_color, lw=1.5)
    # Cercle central
    ax.add_patch(plt.Circle((60, 40), 10, fill=False, color=line_color, lw=1.5))
    # Surface de réparation (droite)
    ax.add_patch(mpatches.Rectangle((102, 18), 18, 44, fill=False, edgecolor=line_color, lw=1.5))
    ax.add_patch(mpatches.Rectangle((114, 30), 6, 20, fill=False, edgecolor=line_color, lw=1.5))
    # Surface de réparation (gauche)
    ax.add_patch(mpatches.Rectangle((0, 18), 18, 44, fill=False, edgecolor=line_color, lw=1.5))
    ax.add_patch(mpatches.Rectangle((0, 30), 6, 20, fill=False, edgecolor=line_color, lw=1.5))
    # Buts
    ax.add_patch(mpatches.Rectangle((120, 36), 2, 8, fill=False, edgecolor=line_color, lw=2))
    ax.add_patch(mpatches.Rectangle((-2, 36), 2, 8, fill=False, edgecolor=line_color, lw=2))
    return ax

def visualize_attention(model, graph, ax=None):
    """Run the model on a graph and visualise GATv2 attention weights on the pitch."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 8))

    draw_pitch(ax, pitch_color='#2c3e50')

    # 1. Forward pass with return_attention=True
    batch = torch.zeros(graph.num_nodes, dtype=torch.long).to(DEVICE)
    x = graph.x.to(DEVICE)
    edge_index = graph.edge_index.to(DEVICE)

    with torch.no_grad():
        logits, (att_edge_index, att_weights) = model(x, edge_index, batch, return_attention=True)
        prob = torch.sigmoid(logits).item()

    # Attention weights are multi-head [E, H] — average across heads
    if att_weights.dim() > 1:
        att_weights = att_weights.mean(dim=1)

    att_edge_index = att_edge_index.cpu().numpy()
    att_weights = att_weights.cpu().numpy()
    x = x.cpu().numpy()

    # 2. Extract coordinates and roles
    # Feature layout: [x_norm, y_norm, is_shooter, is_teammate, is_opponent, is_keeper, dist_goal, dist_shooter, angle]
    coords_x = x[:, 0] * PITCH_LENGTH
    coords_y = x[:, 1] * PITCH_WIDTH

    is_shooter = x[:, 2] == 1.0
    is_teammate = x[:, 3] == 1.0
    is_opponent = x[:, 4] == 1.0
    is_keeper = x[:, 5] == 1.0

    shooter_idx = np.where(is_shooter)[0][0]

    # Draw incoming edges toward the shooter (attention the shooter pays to others)
    # In PyG GATv2, messages flow source → target; target == shooter_idx
    mask_in = att_edge_index[1] == shooter_idx
    edges_in = att_edge_index[:, mask_in]
    weights_in = att_weights[mask_in]

    max_weight = weights_in.max() if len(weights_in) > 0 else 1.0

    for i in range(edges_in.shape[1]):
        u = edges_in[0, i]  # source
        v = edges_in[1, i]  # target (shooter)
        if u == v:
            continue
        weight = weights_in[i]
        alpha = np.clip(weight / max_weight, 0.1, 1.0)
        lw = 1.0 + (weight / max_weight) * 4.0
        ax.plot([coords_x[u], coords_x[v]], [coords_y[u], coords_y[v]],
                color='yellow', alpha=alpha, linewidth=lw, zorder=2)

    # 3. Draw players
    ax.scatter(coords_x[is_teammate & ~is_shooter], coords_y[is_teammate & ~is_shooter],
               c='dodgerblue', s=150, edgecolors='white', zorder=5, label='Teammate')
    ax.scatter(coords_x[is_opponent & ~is_keeper], coords_y[is_opponent & ~is_keeper],
               c='red', s=150, edgecolors='white', zorder=5, label='Opponent')
    ax.scatter(coords_x[is_keeper], coords_y[is_keeper],
               c='orange', s=200, edgecolors='white', zorder=5, label='Goalkeeper')
    ax.scatter(coords_x[is_shooter], coords_y[is_shooter],
               c='white', marker='*', s=400, edgecolors='black', zorder=6, label='Shooter')

    actual_goal = int(graph.y.item())
    outcome_str = "GOAL" if actual_goal == 1 else "Missed"
    title = f"GNN xG Prediction: {prob:.3f} | Actual outcome: {outcome_str}"

    if hasattr(graph, 'shot_statsbomb_xg') and graph.shot_statsbomb_xg is not None:
        title += f"\nStatsBomb xG: {graph.shot_statsbomb_xg:.3f}"

    ax.set_title(title, fontsize=14, color='white', pad=15)
    ax.legend(loc='lower left', framealpha=0.8)
    return ax

# %% [markdown]
# ## 3. Exemples Pratiques

# %%
# On vérifie qu'on a bien des graphes avant de plotter
if len(test_graphs) > 0:
    # On choisit quelques exemples intéressants
    goals = [g for g in test_graphs if g.y.item() == 1.0]
    misses = [g for g in test_graphs if g.y.item() == 0.0]
    
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    
    if len(goals) > 0:
        visualize_attention(model, goals[0], ax=axes[0])
    if len(misses) > 0:
        visualize_attention(model, misses[0], ax=axes[1])
        
    plt.tight_layout()
    plt.show()
else:
    print("No test graphs available. Run train.py first.")

# %% [markdown]
# ### Comment lire ces graphiques ?
# - L'étoile blanche est le tireur.
# - Les traits jaunes représentent l'attention que porte le tireur aux autres joueurs (couche GATv2).
# - Un trait épais et vif signifie un **poids d'attention très élevé**.
# - Par exemple, le modèle accorde généralement beaucoup d'attention au **gardien de but** ou au **défenseur le plus proche** qui bloque l'angle de tir !

# %% [markdown]
# ## 4. Plus d'exemples : 2 buts vs 2 ratés
#
# Pour mieux saisir le comportement du modèle, on visualise une grille 2×2
# couvrant des situations variées (4 exemples au lieu de 2).

# %%
if len(test_graphs) > 0 and len(goals) >= 2 and len(misses) >= 2:
    fig, axes = plt.subplots(2, 2, figsize=(20, 14))
    fig.patch.set_facecolor('#1a1a1a')

    visualize_attention(model, goals[0],  ax=axes[0, 0])
    visualize_attention(model, goals[1],  ax=axes[0, 1])
    visualize_attention(model, misses[0], ax=axes[1, 0])
    visualize_attention(model, misses[1], ax=axes[1, 1])

    fig.suptitle("Top: scored goals  —  Bottom: missed shots", color='white', fontsize=16, y=0.98)
    plt.tight_layout()
    plt.savefig(ROOT / "notebooks" / "figures" / "attention_4_examples.png",
                dpi=120, bbox_inches='tight', facecolor='#1a1a1a')
    plt.show()

# %% [markdown]
# ## 5. Analyse agrégée — quels joueurs le modèle regarde-t-il en moyenne ?
#
# Pour chaque tir du test set, on extrait les poids d'attention **entrants vers le tireur**
# et on les agrège par rôle (coéquipier / adversaire / gardien). On obtient ainsi une
# distribution globale qui révèle les biais d'attention du modèle.

# %%
def aggregate_shooter_attention(model, graphs):
    """
    For each graph, compute the attention the shooter pays to each role.
    Returns a list of dicts {prob, label, att_teammate, att_opponent, att_keeper}.
    """
    rows = []
    model.eval()
    for g in graphs:
        batch = torch.zeros(g.num_nodes, dtype=torch.long).to(DEVICE)
        x = g.x.to(DEVICE)
        ei = g.edge_index.to(DEVICE)
        with torch.no_grad():
            logits, (att_ei, att_w) = model(x, ei, batch, return_attention=True)
            prob = torch.sigmoid(logits).item()

        if att_w.dim() > 1:
            att_w = att_w.mean(dim=1)
        att_ei = att_ei.cpu().numpy()
        att_w  = att_w.cpu().numpy()
        feats  = g.x.cpu().numpy()

        shooter_candidates = np.where(feats[:, 2] == 1.0)[0]
        if len(shooter_candidates) == 0:
            continue  # graphs without an explicit shooter (rare) are skipped
        shooter_idx = int(shooter_candidates[0])
        mask_in = att_ei[1] == shooter_idx
        srcs    = att_ei[0, mask_in]
        ws      = att_w[mask_in]

        roles = {'teammate': feats[:, 3] == 1.0,
                 'opponent': feats[:, 4] == 1.0,
                 'keeper':   feats[:, 5] == 1.0}

        # Sum (not mean) of attention going from each role into the shooter — total influence
        att_per_role = {f"att_{role}": float(ws[np.isin(srcs, np.where(mask)[0])].sum())
                        for role, mask in roles.items()}

        rows.append({"prob": prob, "label": int(g.y.item()), **att_per_role})
    return rows

print("Computing aggregated attention over test set...")
agg = aggregate_shooter_attention(model, test_graphs)
print(f"Done — {len(agg)} graphs analysed")

import pandas as pd
agg_df = pd.DataFrame(agg)
print("\nMean attention received by the shooter, by role:")
print(agg_df[['att_teammate', 'att_opponent', 'att_keeper']].mean().round(3))

# %% [markdown]
# ### Distribution des poids d'attention par rôle

# %%
fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
roles = [('teammate', 'dodgerblue'), ('opponent', 'red'), ('keeper', 'orange')]
for ax, (role, color) in zip(axes, roles):
    ax.hist(agg_df[f"att_{role}"], bins=40, color=color, alpha=0.75, edgecolor='black')
    ax.set_title(f"Total attention → shooter from {role}s", fontsize=12)
    ax.set_xlabel("attention weight (sum)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("# shots")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. But vs Raté — différences statistiques
#
# Test de Mann-Whitney U sur chaque rôle pour voir si l'attention diffère
# significativement entre tirs qui ont marqué et tirs qui ont raté.

# %%
from scipy.stats import mannwhitneyu

goals_df  = agg_df[agg_df['label'] == 1]
misses_df = agg_df[agg_df['label'] == 0]

print(f"Goals: {len(goals_df)}  |  Misses: {len(misses_df)}\n")
print(f"{'Role':<10}  {'mean (goal)':>12}  {'mean (miss)':>12}  {'p-value':>10}")
print("-" * 50)
for role in ('teammate', 'opponent', 'keeper'):
    col = f"att_{role}"
    stat, pval = mannwhitneyu(goals_df[col], misses_df[col], alternative='two-sided')
    print(f"{role:<10}  {goals_df[col].mean():>12.3f}  {misses_df[col].mean():>12.3f}  {pval:>10.2e}")

# %%
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (role, color) in zip(axes, roles):
    ax.hist(goals_df[f"att_{role}"],  bins=30, alpha=0.55, color='lime',  label='Goal',   density=True)
    ax.hist(misses_df[f"att_{role}"], bins=30, alpha=0.55, color='red',   label='Miss',   density=True)
    ax.set_title(f"Attention to {role} — goal vs miss", fontsize=12)
    ax.set_xlabel("attention weight (sum)")
    ax.legend()
    ax.grid(alpha=0.3)
axes[0].set_ylabel("density")
plt.tight_layout()
plt.savefig(ROOT / "notebooks" / "figures" / "attention_goal_vs_miss.png",
            dpi=120, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 7. Calibration — reliability diagram
#
# Un modèle xG bien calibré doit vérifier : sur l'ensemble des tirs auxquels il
# attribue p≈0.3, environ 30 % doivent finir au fond. On trace la courbe de
# fiabilité **avant** et **après** temperature scaling.

# %%
from sklearn.calibration import calibration_curve

# Recover all test logits and labels using the calibration helpers
from gnn.calibrate import collect_logits

from torch_geometric.loader import DataLoader as PyGDataLoader
test_loader = PyGDataLoader(test_graphs, batch_size=64)
test_logits, test_labels = collect_logits(model, test_loader, DEVICE)

# Load learned temperature from disk
T_path = ROOT / "data" / "models" / "temperature.pt"
T = float(torch.load(T_path)["temperature"]) if T_path.exists() else 1.0
print(f"Loaded temperature T = {T:.4f}")

probs_raw  = torch.sigmoid(test_logits).numpy()
probs_cal  = torch.sigmoid(test_logits / T).numpy()
labels_np  = test_labels.numpy()

# %%
prob_true_raw, prob_pred_raw = calibration_curve(labels_np, probs_raw, n_bins=10, strategy='quantile')
prob_true_cal, prob_pred_cal = calibration_curve(labels_np, probs_cal, n_bins=10, strategy='quantile')

fig, ax = plt.subplots(figsize=(7, 7))
ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Perfectly calibrated')
ax.plot(prob_pred_raw, prob_true_raw, 'o-', color='red',   lw=2, ms=8, label=f'Raw GNN')
ax.plot(prob_pred_cal, prob_true_cal, 's-', color='green', lw=2, ms=8, label=f'Calibrated (T={T:.2f})')
ax.set_xlabel("Predicted probability")
ax.set_ylabel("Empirical goal rate")
ax.set_title("Reliability diagram — before vs after temperature scaling")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(ROOT / "notebooks" / "figures" / "reliability_diagram.png",
            dpi=120, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### Interprétation
#
# - La courbe **rouge** (modèle brut) s'écarte de la diagonale : si elle est sous
#   la diagonale, le modèle est sur-confiant ; si elle est au-dessus, sous-confiant.
# - La courbe **verte** (après temperature scaling) doit coller davantage à la
#   diagonale — c'est exactement ce que la calibration corrige.
# - Pour un modèle xG utilisable en production, la courbe verte est ce qui compte :
#   un xG de 0.3 doit correspondre à ~30 % de buts réels.
