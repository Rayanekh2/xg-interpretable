# xg-interpretable

Pipeline d'Expected Goals (xG) interprétable basé sur **PyTorch Geometric**.

**Projet réalisé en équipe (4 personnes)** — EURECOM, Data Science & IA :
Rayane Khallouf, Anis Lamraoui, Tijani Matallah, Wassim Abad.

**Données** : StatsBomb 360 Open Data. Conformément à la licence StatsBomb, les fichiers de données bruts ne sont pas inclus dans ce dépôt (voir `.gitignore`) ; seul le code de traitement est publié. Source : [StatsBomb Open Data](https://github.com/statsbomb/open-data).

Ce dépôt couvre maintenant les **Phases 2 et 3** du projet :
- **Phase 2** : transformation des tirs StatsBomb 360 en graphes (un graphe par tir).
- **Phase 3** : entraînement d'un GNN (GATv2), évaluation, calibration post-hoc, et analyse d'interprétabilité par les poids d'attention.

## Objectif de la Phase 2

Pour chaque tir :
- créer des **nœuds joueurs** (freeze frame StatsBomb 360),
- construire les **features de nœuds**,
- construire les **arêtes** (KNN + connexions tireur),
- assembler un objet `torch_geometric.data.Data`,
- sauvegarder l'ensemble en `.pt`.

## Objectif de la Phase 3

À partir des graphes de la Phase 2 :
- entraîner un GNN **GATv2** prédisant la probabilité de but (xG),
- évaluer contre le baseline **StatsBomb xG** (AUC, log-loss, Brier),
- corriger la calibration via **temperature scaling** post-entraînement,
- analyser quels joueurs le modèle regarde via les **poids d'attention**.

## Structure du projet

```text
src/
  gnn/
    graph_features.py        # parsing freeze frame + features de nœuds
    graph_edges.py           # construction edge_index
    graph_builder.py         # assemblage d'un graphe PyG
    build_dataset.py         # pipeline complet dataset -> .pt
    model.py                 # XGPredictor (GATv2 + MLP)            ─ Phase 3
    train.py                 # entraînement, augmentation, grid pos_weight ─ Phase 3
    calibrate.py             # temperature scaling post-hoc          ─ Phase 3
notebooks/
  01_eda.ipynb
  phase2_validation.ipynb    # validation Phase 2
  02_interpretability.ipynb  # poids d'attention + reliability       ─ Phase 3
data/
  shots_360_with_frames.pkl
  processed/
    graphs_k5.pt
  models/                                                        ─── Phase 3
    best_model.pt
    results.json
    calibration.json         # T appris + métriques avant/après
    temperature.pt
    pos_weight_comparison.json
    run_pw{auto,4.0,2.0,1.0}/  # runs isolés du grid search
```

## Environnement et installation

### 1) Prérequis

- Python 3.11 recommandé
- macOS / Linux / Windows

### 2) Créer et activer un environnement virtuel

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3) Installer les dépendances

```bash
pip install -r requirements.txt
```

Contenu actuel de `requirements.txt` :
- `numpy==1.26.4`
- `torch==2.2.2`
- `torchvision`, `torchaudio`, `torch-geometric`
- `pandas`, `matplotlib`, `scikit-learn`, `scipy`
- `jupyter`, `ipykernel`, `notebook`

## Données attendues

Le script cherche automatiquement le fichier source dans :
1. `shots_360_with_frames.pkl`
2. `data/shots_360_with_frames.pkl`
3. `data/processed/shots_360_with_frames.pkl`

Colonnes minimales requises :
- `freeze_frame`
- `x`, `y`
- `keeper_visible`
- `goal`

Colonnes metadata optionnelles mais utilisées si présentes :
- `id` (shot_id)
- `match_id`
- `competition_id`

## Features de nœuds

Chaque nœud contient 9 features :

1. `x_norm`
2. `y_norm`
3. `is_shooter`
4. `is_teammate`
5. `is_opponent`
6. `is_keeper`
7. `distance_to_goal`
8. `distance_to_shooter`
9. `angle_to_goal`

Notes importantes :
- Les coordonnées joueurs sont **clampées** aux bornes terrain StatsBomb (`x ∈ [0, 120]`, `y ∈ [0, 80]`) pour garantir `x_norm`, `y_norm` dans `[0, 1]`.
- Si le gardien n'est pas visible, un gardien par défaut est imputé en `(120, 40)`.

## Construction des arêtes

- Base : **KNN** sur positions joueurs (`k=5` par défaut).
- Renforcement : connexions tireur ↔ tous les autres nœuds.
- Format final : `edge_index` de shape `[2, E]`.

## Construction du dataset (Phase 2)

```bash
python -m src.gnn.build_dataset
```

Sortie attendue :
- `Saved graphs to: data/processed/graphs_k5.pt`
- statistiques globales (`num_graphs`, nœuds, arêtes, positive rate, graphes <3 nœuds)

## Validation Phase 2 (notebook)

`notebooks/phase2_validation.ipynb` couvre :
1. chargement d'un petit échantillon,
2. sanity checks par graphe (`x`, `edge_index`, `y`),
3. vérifications métier (shooter, keeper, rôles),
4. visualisation des graphes,
5. stats globales,
6. rechargement et validation du `.pt` final.

### Résultats Phase 2 obtenus

- Graphes construits : `7259 / 7259` (100 %)
- `positive_rate` : ~`0.1101`
- `avg_nodes` : ~`14.89` (min `2`, max `22`)
- `avg_edges` : ~`112.48` (min `2`, max `184`)
- Fichier final généré : `data/processed/graphs_k5.pt`

## Phase 3 — Entraînement, calibration, interprétabilité

### Architecture du modèle (`src/gnn/model.py`)

`XGPredictor` :
- `num_layers × GATv2Conv` (4 têtes, hidden=64, dropout=0.3) suivi de BatchNorm + ELU,
- pooling global `mean ‖ max`,
- tête MLP → logit scalaire,
- la dernière couche GAT peut renvoyer ses poids d'attention pour l'interprétabilité.

### Split chronologique (conforme au sujet)

Conformément à la consigne du projet, les graphes sont découpés **au niveau du match**
selon l'ordre temporel `(season_name, match_id)` ascendant :

| Split | Saisons couvertes                                | Nb tirs |
|:-----:|---------------------------------------------------|:-------:|
| train | 2020 (Euro), 2022 (WC + Women's Euro), 2023 (Women's WC) | 5 074 |
| val   | 2023/2024 (Bundesliga, début)                    | 732   |
| test  | 2023/2024 (Bundesliga, fin) + 2024 (Euro)        | 1 453 |

Aucun match n'apparaît à la fois en train et en test : la fonction
`chronological_split_graphs()` regroupe les tirs par `match_id` avant l'attribution.

### Entraînement (`src/gnn/train.py`)

```bash
python -m src.gnn.train               # default: chrono split, augmentation, pos_weight=auto
python -m src.gnn.train --compare     # grid search pos_weight
```

Le script :
- charge `data/processed/graphs_k5.pt`,
- applique le split chronologique 70/10/20,
- applique une **data augmentation** (flip-y) sur le **train uniquement** (10 148 graphes),
- entraîne avec early stopping (patience 20),
- évalue sur le test set : AUC, **PR-AUC**, Brier, LogLoss, **F1@0.5**, **F1 best**,
- compare au baseline StatsBomb sur le même test set.

#### Comparaison des `pos_weight` (split chronologique, dataset augmenté)

| `pos_weight` | best epoch | val AUC | Test AUC | Brier  |
|:------------:|:----------:|:-------:|:--------:|:------:|
| auto (7.87)  | 10         | 0.7992  | 0.7836   | 0.3455 |
| **1.0**      | 30         | 0.8006  | 0.7755   | **0.1064** |

`pos_weight=1.0` est retenu comme modèle final pour son équilibre discrimination/calibration.

### Calibration post-hoc (`src/gnn/calibrate.py`)

Temperature scaling : `p_calibré = sigmoid(logit / T)`.

```bash
python -m src.gnn.calibrate
```

`T = 0.57` appris sur le val set chronologique.

### Régression logistique (`src/gnn/baseline_lr.py`)

Baseline classique imposée par le sujet :
*"demonstrate that a multidimensional spatial representation reduces prediction
error rates compared to classical logistic regressions"*.

```bash
python -m src.gnn.baseline_lr
```

Features : `x`, `y`, `distance`, `angle`, `keeper_visible`, `keeper_dist_to_goal`.
Même split chronologique 70/10/20 que le GNN, `StandardScaler` + `LogisticRegression`.

### Comparaison finale — test set chronologique (1 453 tirs, 9.9 % de buts)

| Métrique  | LR baseline | GNN brut | **GNN calibré (T=0.57)** | StatsBomb xG |
|:---------:|:-----------:|:--------:|:------------------------:|:------------:|
| AUC       | 0.7352      | 0.7755   | **0.7755**               | 0.8179       |
| PR-AUC    | 0.2218      | 0.3916   | **0.3916**               | 0.4619       |
| Brier     | 0.0839      | 0.1064   | **0.0970**               | 0.0691       |
| LogLoss   | 0.2920      | 0.3608   | **0.3237**               | 0.2473       |
| F1 @ 0.5  | 0.0000      | 0.4038   | **0.4038**               | 0.3673       |
| F1 best   | 0.3239      | 0.4214   | **0.4214**               | 0.4565       |

**Lecture honnête :**
- Le **GNN bat largement la régression logistique** sur les métriques de discrimination
  (AUC +4 pts, PR-AUC +17 pts, F1@0.5 immense vs 0). La représentation spatiale apporte
  donc une vraie valeur ajoutée pour distinguer un but d'un raté.
- En **calibration brute (Brier, LogLoss), la LR reste légèrement meilleure** : un modèle
  simple bien régularisé est dur à battre quand `distance` et `angle` portent l'essentiel
  du signal.
- Le baseline **StatsBomb xG** reste devant sur tout sauf le F1@0.5 — c'est attendu :
  StatsBomb dispose de features additionnelles (technique de tir, type d'action…)
  que nous n'avons pas encodées dans le graphe.

### Interprétabilité (`notebooks/02_interpretability.ipynb`)

Le notebook couvre :

1. chargement du modèle final + données test,
2. visualisation d'attention sur 2 puis 4 exemples (buts vs ratés),
3. **agrégation des poids d'attention** sur tout le test set par rôle (coéquipier / adversaire / gardien),
4. **comparaison statistique but vs raté** (test de Mann-Whitney U),
5. **reliability diagram** avant/après temperature scaling.

#### Résultats clés

Sur les 1 088 tirs du test set (1 graphe sans tireur exclu) :

| Rôle      | Attention moyenne (but) | Attention moyenne (raté) | p-value (Mann-Whitney) |
|:---------:|:-----------------------:|:------------------------:|:----------------------:|
| Coéquipier| 0.265                   | 0.317                    | 1.7 × 10⁻⁵             |
| Adversaire| 0.477                   | 0.514                    | 0.60                   |
| Gardien   | 0.142                   | 0.106                    | 0.09                   |

Lecture : **le tireur d'un but porte significativement moins d'attention à ses coéquipiers** (et tend à plus regarder le gardien) que sur un tir manqué — un comportement appris cohérent avec l'intuition footballistique.

## Commandes utiles

```bash
# Activer l'env
source .venv/bin/activate

# Phase 2 — construction dataset
python -m src.gnn.build_dataset

# Phase 3 — entraînement (avec augmentation par défaut)
python -m src.gnn.train

# Phase 3 — grid search pos_weight
python -m src.gnn.train --compare

# Phase 3 — calibration du modèle final
python -m src.gnn.calibrate

# Lancer Jupyter (ou ouvrir les .py via VS Code, cellules `# %%`)
jupyter notebook
```

## Dépannage

### Erreur pickle : `ModuleNotFoundError: No module named 'numpy._core.numeric'`

Vient d'une incompatibilité entre la version NumPy utilisée pour sérialiser le pickle et celle de l'environnement courant. `src/gnn/build_dataset.py` inclut un fallback de compatibilité (`numpy._core` ↔ `numpy.core`).

### Warning OpenMP / threadpoolctl

Des warnings OpenMP peuvent apparaître selon l'environnement local. Ils n'ont pas bloqué la génération du dataset ni l'entraînement.

## Suite possible (Phase 4)

- ajouter des features d'arêtes (distance, angle relatif),
- intégrer le contexte temporel (séquence d'actions avant le tir),
- enrichir l'analyse d'interprétabilité (GNNExplainer, contrefactuels),
- exporter une démo Streamlit / dashboard pour visualiser un tir + xG calibré + attention.
