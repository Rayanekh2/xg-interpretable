#!/usr/bin/env python
# coding: utf-8

# # Phase 1 — Setup & Exploration
# **Projet : Interprétabilité structurée du GNN pour xG**
# 
# Objectif : extraire tous les tirs avec freeze-frames StatsBomb 360, nettoyer le DataFrame, et faire une première EDA.
# 
# Seules les **11 compétitions avec données 360** sont utilisées.

# ## 0. Installation

# In[4]:


# get_ipython().system('pip install statsbombpy matplotlib seaborn pandas numpy -q')


# ## 1. Imports

# In[5]:


import warnings
warnings.filterwarnings('ignore')  # supprime le NoAuthWarning de statsbombpy

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from statsbombpy import sb

pd.set_option('display.max_columns', None)
pd.set_option('display.max_colwidth', 60)


# ## 2. Compétitions avec données 360 disponibles
# 
# Seules ces 11 compétitions ont des freeze-frames exploitables.

# In[6]:


# (competition_id, season_id) pour les 11 compétitions avec 360
COMPETITIONS_360 = [
    (9,   281),   # Bundesliga 2023/24
    (43,  106),   # FIFA World Cup 2022
    (11,  90),    # La Liga 2020/21
    (7,   108),   # Ligue 1 2021/22
    (7,   235),   # Ligue 1 2022/23
    (44,  107),   # MLS 2023
    (55,  43),    # UEFA Euro 2020
    (55,  282),   # UEFA Euro 2024
    (53,  106),   # Women's Euro 2022
    (53,  282),   # Women's Euro 2025 (si disponible)
    (72,  107),   # Women's World Cup 2023
]

# Vérification : afficher les compétitions disponibles dans statsbombpy
all_comps = sb.competitions()
print(f"Total compétitions disponibles : {len(all_comps)}")
all_comps.head()


# In[7]:


# Filtrer pour ne garder que les 11 compétitions 360
comp_ids = [(c, s) for c, s in COMPETITIONS_360]
comps_360 = all_comps[
    all_comps.apply(lambda r: (r['competition_id'], r['season_id']) in comp_ids, axis=1)
].reset_index(drop=True)

print(f"Compétitions 360 trouvées : {len(comps_360)}")
comps_360[['competition_id', 'season_id', 'competition_name', 'season_name']]


# ## 3. Extraction des matchs et des tirs avec freeze-frames
# 
# Pour chaque compétition 360, on récupère tous les matchs, puis les événements de type `Shot` avec leur freeze-frame 360.

# In[8]:


def extract_shots_for_competition(competition_id, season_id, comp_name, season_name):
    """
    Extrait tous les tirs avec freeze-frames 360 pour une compétition.
    - flatten_attrs=True  → shot_statsbomb_xg, shot_outcome, etc. à plat
    - merge 360 inline    → colonnes freeze_frame + visible_area ajoutées
    - 404 / JSONDecodeError gérés silencieusement (matchs sans 360 sur GitHub)
    """
    try:
        matches = sb.matches(competition_id=competition_id, season_id=season_id)
    except Exception as e:
        print(f"  [SKIP] {comp_name} {season_name} — {e}")
        return pd.DataFrame()

    print(f"  {comp_name} {season_name} : {len(matches)} matchs")
    shots_list = []
    n_no_shots, n_no_frames, n_empty_merge, n_errors = 0, 0, 0, 0

    for match_id in matches['match_id']:
        try:
            # ── Shots (attributs à plat) ──────────────────────────────────────
            events = sb.events(match_id=match_id, split=True, flatten_attrs=True)
            shots  = events.get('shots', pd.DataFrame())
            if shots.empty:
                n_no_shots += 1
                continue

            # ── Frames 360 ───────────────────────────────────────────────────
            raw = sb.frames(match_id=match_id)

            if not isinstance(raw, pd.DataFrame) or raw.empty or 'id' not in raw.columns:
                n_no_frames += 1
                continue

            # ── Reconstruction freeze_frame (groupby par event id) ────────────
            pcols = [c for c in ['location', 'actor', 'teammate', 'keeper'] if c in raw.columns]
            if not pcols:
                n_no_frames += 1
                continue

            raw = raw.copy()
            raw['_player'] = raw[pcols].to_dict('records')
            has_vis = 'visible_area' in raw.columns

            rows = []
            for eid, grp in raw.groupby('id', sort=False):
                rows.append({
                    'id':           eid,
                    'freeze_frame': grp['_player'].tolist(),
                    'visible_area': grp['visible_area'].iloc[0] if has_vis else None,
                })
            frames_grouped = pd.DataFrame(rows)

            if frames_grouped.empty:
                n_no_frames += 1
                continue

            # ── Merge shots ↔ frames ──────────────────────────────────────────
            merged = shots.merge(frames_grouped, on='id', how='inner')
            if merged.empty:
                n_empty_merge += 1
                continue

            merged['match_id']         = match_id
            merged['competition_id']   = competition_id
            merged['season_id']        = season_id
            merged['competition_name'] = comp_name
            merged['season_name']      = season_name
            shots_list.append(merged)

        except Exception as e:
            msg = str(e)
            # 404 = pas de fichier 360 pour ce match → silencieux
            if '404' in msg or 'JSONDecodeError' in msg or 'json' in msg.lower():
                n_no_frames += 1
            else:
                n_errors += 1
                if n_errors <= 2:
                    print(f"  [ERR] match {match_id}: {type(e).__name__}: {e}")

    print(f"    ✓ {len(shots_list)} matchs ok | "
          f"no_shots={n_no_shots} | no_frames={n_no_frames} | "
          f"empty_merge={n_empty_merge} | errors={n_errors}")

    return pd.concat(shots_list, ignore_index=True) if shots_list else pd.DataFrame()


# In[9]:


all_shots = []
for _, row in comps_360.iterrows():
    print(f"→ Traitement : {row['competition_name']} {row['season_name']}")
    shots = extract_shots_for_competition(
        row['competition_id'], row['season_id'],
        row['competition_name'], row['season_name']
    )
    if not shots.empty:
        all_shots.append(shots)

df_shots = pd.concat(all_shots, ignore_index=True)
print(f"\nTotal tirs extraits : {len(df_shots):,}")
print(f"Colonnes disponibles : {list(df_shots.columns)}")


# ## 4. Nettoyage du DataFrame

# In[10]:


print("Colonnes disponibles :")
print(df_shots.columns.tolist())


# In[11]:


# Colonnes utiles pour le projet xG + GNN
KEEP_COLS = [
    'id',               # event_uuid
    'match_id',
    'competition_id', 'season_id', 'competition_name', 'season_name',
    'index',            # ordre dans le match
    'period', 'timestamp', 'minute', 'second',
    'team', 'player',
    'location',         # [x, y] position du tireur
    'shot_statsbomb_xg',
    'shot_outcome',
    'shot_technique',
    'shot_body_part',
    'shot_type',
    'shot_first_time',
    'shot_aerial_won',
    'shot_end_location',
    'shot_key_pass_id',
    'under_pressure',
    'freeze_frame',     # positions des joueurs (données 360)
    'visible_area',     # zone visible caméra
]

# Ne garder que les colonnes disponibles
available = [c for c in KEEP_COLS if c in df_shots.columns]
df_clean = df_shots[available].copy()

print(f"Colonnes conservées : {len(available)} / {len(KEEP_COLS)}")
print(f"Colonnes manquantes : {set(KEEP_COLS) - set(available)}")


# In[12]:


# Extraire x, y du tireur depuis la colonne 'location'
df_clean['x'] = df_clean['location'].apply(lambda loc: loc[0] if isinstance(loc, list) else np.nan)
df_clean['y'] = df_clean['location'].apply(lambda loc: loc[1] if isinstance(loc, list) else np.nan)

# Binariser l'issue : 1 = but, 0 = non-but
if 'shot_outcome' in df_clean.columns:
    df_clean['goal'] = df_clean['shot_outcome'].apply(
        lambda o: 1 if (isinstance(o, dict) and o.get('name') == 'Goal')
                    or o == 'Goal' else 0
    )

# Nettoyer les booléens
for col in ['shot_first_time', 'shot_aerial_won', 'under_pressure']:
    if col in df_clean.columns:
        df_clean[col] = df_clean[col].fillna(False).astype(bool)

# Supprimer les lignes sans xG ou sans position
before = len(df_clean)
df_clean = df_clean.dropna(subset=['shot_statsbomb_xg', 'x', 'y'])
print(f"Lignes supprimées (xG/position manquants) : {before - len(df_clean)}")
print(f"Dataset final : {len(df_clean):,} tirs")


# In[13]:


df_clean.head(3)


# In[14]:


# Résumé statistique
print(f"Tirs totaux : {len(df_clean):,}")
print(f"Buts : {df_clean['goal'].sum():,} ({df_clean['goal'].mean()*100:.1f}%)")
print(f"xG moyen : {df_clean['shot_statsbomb_xg'].mean():.3f}")
print(f"\nRépartition par compétition :")
print(df_clean.groupby('competition_name')['id'].count().sort_values(ascending=False))


# ## 5. Structure des données 360
# 
# Comprendre comment sont encodées les positions des joueurs dans `freeze_frame`.

# In[15]:


# Inspecter un freeze_frame exemple
sample = df_clean[df_clean['freeze_frame'].notna()].iloc[0]
print(f"Match : {sample['match_id']} | Joueur : {sample['player']}")
print(f"Position tireur : x={sample['x']:.1f}, y={sample['y']:.1f}")
print(f"\nFreeze frame ({len(sample['freeze_frame'])} joueurs) :")

ff_df = pd.DataFrame(sample['freeze_frame'])
ff_df['loc_x'] = ff_df['location'].apply(lambda l: l[0])
ff_df['loc_y'] = ff_df['location'].apply(lambda l: l[1])
ff_df.drop(columns='location').head(10)


# In[16]:


def parse_freeze_frame(freeze_frame):
    """Parse un freeze_frame en DataFrame structuré."""
    if not isinstance(freeze_frame, list) or len(freeze_frame) == 0:
        return pd.DataFrame()
    df = pd.DataFrame(freeze_frame)
    df['loc_x'] = df['location'].apply(lambda l: l[0] if isinstance(l, list) else np.nan)
    df['loc_y'] = df['location'].apply(lambda l: l[1] if isinstance(l, list) else np.nan)
    df['role'] = df.apply(
        lambda r: 'keeper' if r.get('keeper') else
                  ('actor'    if r.get('actor')  else
                  ('teammate' if r.get('teammate') else 'opponent')),
        axis=1
    )
    return df[['loc_x', 'loc_y', 'role', 'teammate', 'actor', 'keeper']]

# Test
parse_freeze_frame(sample['freeze_frame'])


# ## 5b. Problème du gardien non visible
# 
# La majorité des freeze-frames ne contiennent pas le gardien (hors champ caméra).  
# **Stratégie retenue** : garder tous les tirs, estimer la position du gardien à `(120, 40)` (centre du but) quand il est absent, et ajouter un flag `keeper_visible` pour que le GNN apprenne à pondérer cette incertitude.

# In[17]:


# --- Quantification du problème ---
def has_keeper(freeze_frame):
    if not isinstance(freeze_frame, list):
        return False
    return any(p.get('keeper', False) for p in freeze_frame)

df_clean['keeper_visible'] = df_clean['freeze_frame'].apply(has_keeper)

n_total = len(df_clean)
n_with    = df_clean['keeper_visible'].sum()
n_without = n_total - n_with

print(f"Tirs totaux          : {n_total:,}")
print(f"Gardien VISIBLE      : {n_with:,}  ({n_with/n_total*100:.1f}%)")
print(f"Gardien NON visible  : {n_without:,} ({n_without/n_total*100:.1f}%)")

# Par compétition
keeper_by_comp = df_clean.groupby('competition_name')['keeper_visible'].agg(['sum', 'count'])
keeper_by_comp['pct_visible'] = keeper_by_comp['sum'] / keeper_by_comp['count'] * 100
keeper_by_comp.columns = ['avec_gardien', 'total', 'pct_visible']
keeper_by_comp.sort_values('pct_visible', ascending=False)


# In[18]:


# --- Biais de sélection : est-ce que le xG diffère selon la visibilité du gardien ? ---
xg_visible  = df_clean[df_clean['keeper_visible']]['shot_statsbomb_xg']
xg_hidden   = df_clean[~df_clean['keeper_visible']]['shot_statsbomb_xg']
goal_visible = df_clean[df_clean['keeper_visible']]['goal'].mean()
goal_hidden  = df_clean[~df_clean['keeper_visible']]['goal'].mean()

print("Pourquoi on ne peut PAS ignorer les tirs sans gardien visible :")
print(f"  xG moyen (gardien visible)     : {xg_visible.mean():.3f}  — taux de but : {goal_visible*100:.1f}%")
print(f"  xG moyen (gardien non visible) : {xg_hidden.mean():.3f}  — taux de but : {goal_hidden*100:.1f}%")
print()
print("→ Les tirs sans gardien visible ont un xG différent → biais si on les supprime.")


# In[19]:


# --- Imputation : position par défaut du gardien quand absent ---
KEEPER_DEFAULT_X = 120.0  # centre du but (terrain 120x80)
KEEPER_DEFAULT_Y = 40.0

def get_keeper_position(freeze_frame, keeper_visible):
    """
    Retourne (keeper_x, keeper_y).
    Si le gardien est visible dans le freeze_frame → sa vraie position.
    Sinon → position par défaut (centre du but).
    """
    if keeper_visible and isinstance(freeze_frame, list):
        for player in freeze_frame:
            if player.get('keeper', False):
                loc = player.get('location', [])
                if len(loc) == 2:
                    return loc[0], loc[1]
    return KEEPER_DEFAULT_X, KEEPER_DEFAULT_Y

df_clean[['keeper_x', 'keeper_y']] = df_clean.apply(
    lambda r: get_keeper_position(r['freeze_frame'], r['keeper_visible']),
    axis=1, result_type='expand'
)

# Distance gardien - centre du but (mesure de son engagement)
df_clean['keeper_dist_to_goal'] = np.sqrt(
    (df_clean['keeper_x'] - KEEPER_DEFAULT_X)**2 +
    (df_clean['keeper_y'] - KEEPER_DEFAULT_Y)**2
)

print("Distribution de la position du gardien (quand visible) :")
visible_keepers = df_clean[df_clean['keeper_visible']]
print(f"  keeper_x : mean={visible_keepers['keeper_x'].mean():.1f}, "
      f"std={visible_keepers['keeper_x'].std():.1f}")
print(f"  keeper_y : mean={visible_keepers['keeper_y'].mean():.1f}, "
      f"std={visible_keepers['keeper_y'].std():.1f}")
print(f"  dist_to_goal : mean={visible_keepers['keeper_dist_to_goal'].mean():.1f}m")
print(f"\nColonnes ajoutées : keeper_visible, keeper_x, keeper_y, keeper_dist_to_goal")
df_clean[['keeper_visible', 'keeper_x', 'keeper_y', 'keeper_dist_to_goal']].head()


# ## 6. EDA — Visualisations
# 
# ### 6.1 Heatmap des positions de tir

# In[20]:


def draw_pitch(ax, pitch_color='white', line_color='black'):
    """Dessine un terrain StatsBomb (120x80)."""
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


# In[21]:


fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# -- Heatmap tous les tirs --
ax = draw_pitch(axes[0])
ax.hexbin(df_clean['x'], df_clean['y'], gridsize=30, cmap='YlOrRd', alpha=0.8, mincnt=1)
ax.set_title('Heatmap — Tous les tirs', fontsize=14, fontweight='bold')

# -- Heatmap buts seulement --
goals = df_clean[df_clean['goal'] == 1]
ax2 = draw_pitch(axes[1])
ax2.hexbin(goals['x'], goals['y'], gridsize=25, cmap='YlOrRd', alpha=0.8, mincnt=1)
ax2.set_title(f'Heatmap — Buts ({len(goals):,})', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('heatmap_shots.png', dpi=150, bbox_inches='tight')
# plt.show()


# ### 6.2 Distribution du xG StatsBomb

# In[22]:


fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Distribution xG
axes[0].hist(df_clean['shot_statsbomb_xg'], bins=50, color='steelblue', edgecolor='white', alpha=0.8)
axes[0].set_xlabel('xG StatsBomb', fontsize=12)
axes[0].set_ylabel('Nombre de tirs', fontsize=12)
axes[0].set_title('Distribution du xG', fontsize=14, fontweight='bold')
axes[0].axvline(df_clean['shot_statsbomb_xg'].mean(), color='red', linestyle='--', label=f"Moyenne : {df_clean['shot_statsbomb_xg'].mean():.3f}")
axes[0].legend()

# xG par compétition
comp_xg = df_clean.groupby('competition_name')['shot_statsbomb_xg'].mean().sort_values()
axes[1].barh(comp_xg.index, comp_xg.values, color='steelblue', alpha=0.8)
axes[1].set_xlabel('xG moyen', fontsize=12)
axes[1].set_title('xG moyen par compétition', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('xg_distribution.png', dpi=150, bbox_inches='tight')
# plt.show()


# ### 6.3 Taux de but par zone (distance & angle)

# In[23]:


# Distance au but (centre des buts = [120, 40])
GOAL_X, GOAL_Y = 120, 40
df_clean['distance'] = np.sqrt((df_clean['x'] - GOAL_X)**2 + (df_clean['y'] - GOAL_Y)**2)

# Angle au but (entre les deux poteaux)
POST1_Y, POST2_Y = 36, 44
df_clean['angle'] = np.abs(
    np.arctan2(
        (df_clean['x'] - GOAL_X) * (POST2_Y - POST1_Y),
        (df_clean['x'] - GOAL_X)**2 + (df_clean['y'] - GOAL_Y)**2 - ((POST2_Y - POST1_Y)/2)**2
    )
) * (180 / np.pi)

# Bins distance
df_clean['distance_bin'] = pd.cut(df_clean['distance'], bins=[0, 6, 12, 18, 25, 35, 120], 
                                   labels=['0-6m', '6-12m', '12-18m', '18-25m', '25-35m', '>35m'])

goal_rate = df_clean.groupby('distance_bin', observed=True)['goal'].agg(['mean', 'count'])
goal_rate.columns = ['taux_but', 'nb_tirs']

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(goal_rate.index.astype(str), goal_rate['taux_but'] * 100, color='steelblue', alpha=0.8)
ax.set_xlabel('Distance au but', fontsize=12)
ax.set_ylabel('Taux de but (%)', fontsize=12)
ax.set_title('Taux de but par distance', fontsize=14, fontweight='bold')

# Annotations
for bar, (_, row) in zip(bars, goal_rate.iterrows()):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f"n={int(row['nb_tirs']):,}", ha='center', va='bottom', fontsize=9, color='gray')

plt.tight_layout()
plt.savefig('goal_rate_by_distance.png', dpi=150, bbox_inches='tight')
# plt.show()


# ### 6.4 Visualisation d'un freeze-frame (exemple)

# In[24]:


# Choisir un tir avec un freeze-frame non vide
sample_idx = df_clean[df_clean['freeze_frame'].apply(
    lambda ff: isinstance(ff, list) and len(ff) > 3
)].index[0]

shot = df_clean.loc[sample_idx]
ff = parse_freeze_frame(shot['freeze_frame'])

fig, ax = plt.subplots(figsize=(14, 9))
draw_pitch(ax, pitch_color='#1a472a', line_color='white')

COLORS = {'keeper': 'yellow', 'teammate': 'dodgerblue', 'opponent': 'red', 'actor': 'white'}

for role, group in ff.groupby('role'):
    ax.scatter(group['loc_x'], group['loc_y'], c=COLORS.get(role, 'gray'),
               s=200, zorder=5, label=role, edgecolors='black', linewidth=1.5)

# Tireur
ax.scatter(shot['x'], shot['y'], c='white', s=300, marker='*', zorder=10, label='tireur', edgecolors='black')

ax.set_title(
    f"Freeze-frame — {shot['player']} | xG={shot['shot_statsbomb_xg']:.2f} | {'BUT' if shot['goal'] else 'Raté'}",
    color='white', fontsize=13, fontweight='bold'
)
ax.legend(loc='lower left', framealpha=0.7)
plt.tight_layout()
plt.savefig('freeze_frame_example.png', dpi=150, bbox_inches='tight')
# plt.show()


# ## 7. Sauvegarde du dataset nettoyé

# In[25]:


# Sauvegarder sans la colonne freeze_frame (trop volumineuse pour CSV)
df_clean_csv = df_clean.drop(columns=['freeze_frame', 'visible_area', 'location'], errors='ignore')
df_clean_csv.to_csv('shots_360_clean.csv', index=False)
print(f"CSV sauvegardé : shots_360_clean.csv ({len(df_clean_csv):,} lignes)")

# Sauvegarder avec freeze_frames en pickle (pour le GNN plus tard)
df_clean.to_pickle('shots_360_with_frames.pkl')
print("Pickle sauvegardé : shots_360_with_frames.pkl")


# In[26]:


#cellule de vérification des résultats :

# 1. Volume des données
print(f"Tirs totaux : {len(df_clean):,}")
print(f"Compétitions présentes : {df_clean['competition_name'].nunique()}")
print()

# 2. Taux de buts
print(f"Taux de buts : {df_clean['goal'].mean()*100:.1f}%")
print("(attendu : entre 9% et 12%)")
print()

# 3. Gardien visible
print(f"Gardien visible : {df_clean['keeper_visible'].mean()*100:.1f}%")
print()

# 4. Freeze frames nulles ou vides
print(f"Freeze frames nulles : {df_clean['freeze_frame'].isna().sum()}")
print(f"Freeze frames vides : {df_clean['freeze_frame'].apply(lambda x: isinstance(x, list) and len(x) == 0).sum()}")
print()

# 5. xG décroissant avec la distance
print("xG moyen par distance (doit décroître) :")
print(df_clean.groupby('distance_bin', observed=True)['shot_statsbomb_xg'].mean().round(3))
print()

# 6. Split chronologique
print("Tirs par saison :")
print(df_clean.groupby('season_name')['id'].count().sort_index())


# ## 8. Résumé — Ce qu'on a compris
# 
# ### Structure des données 360
# | Champ | Description |
# |---|---|
# | `id` (event_uuid) | Lien entre événement et freeze-frame |
# | `freeze_frame` | Liste de dicts : `location [x,y]`, `teammate`, `actor`, `keeper` |
# | `visible_area` | Polygone de la zone visible par la caméra |
# | `location` (tir) | `[x, y]` position du tireur (terrain 120×80) |
# 
# ### Encodage des rôles dans freeze_frame
# - `actor=True` → le tireur lui-même
# - `teammate=True, actor=False` → coéquipier
# - `teammate=False` → adversaire
# - `keeper=True` → gardien (toujours adversaire)
# 
# ### Prochaines étapes (Phase 2)
# - Construire les graphes pour le GNN : nœuds = joueurs, arêtes = relations spatiales
# - Features par nœud : `[x, y, role_encoding, distance_au_tireur, angle_au_but]`
# - Features globales : `[x_tireur, y_tireur, distance, angle, sous_pression]`
# - Architecture : GATv2 (Graph Attention Network v2) avec couche d'attention interprétable
