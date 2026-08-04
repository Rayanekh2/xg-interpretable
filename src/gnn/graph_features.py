import numpy as np
import torch

# StatsBomb pitch constants (120x80)
GOAL_X, GOAL_Y = 120.0, 40.0
MAX_DISTANCE = 50.0  # normalisation cap for shot distance
POST1_Y, POST2_Y = 36.0, 44.0
KEEPER_DEFAULT_X, KEEPER_DEFAULT_Y = 120.0, 40.0

PITCH_LENGTH = 120.0
PITCH_WIDTH = 80.0


def compute_angle_to_goal(x, y):
    """Compute the angle to goal from position (x, y)."""
    angle = np.abs(
        np.arctan2(
            (x - GOAL_X) * (POST2_Y - POST1_Y),
            (x - GOAL_X) ** 2 + (y - GOAL_Y) ** 2 - ((POST2_Y - POST1_Y) / 2) ** 2,
        )
    ) * (180 / np.pi)
    return angle


def compute_distance_to_goal(x, y):
    """Compute the distance to the center of the goal."""
    return np.sqrt((x - GOAL_X) ** 2 + (y - GOAL_Y) ** 2)


def parse_players(freeze_frame):
    """
    Parse StatsBomb freeze_frame players and impute keeper if missing.

    Returns:
        players: list[dict] with keys x, y, role
    """
    if not isinstance(freeze_frame, list) or len(freeze_frame) == 0:
        return []

    players = []
    has_keeper = False

    for p in freeze_frame:
        loc = p.get('location', [])
        if not isinstance(loc, list) or len(loc) < 2:
            continue

        # Some 360 freeze-frame coordinates can be slightly out of pitch bounds.
        # Clamp to StatsBomb pitch limits to keep normalized features in [0, 1].
        px = float(np.clip(float(loc[0]), 0.0, PITCH_LENGTH))
        py = float(np.clip(float(loc[1]), 0.0, PITCH_WIDTH))

        if p.get('keeper', False):
            role = 'keeper'
            has_keeper = True
        elif p.get('actor', False):
            role = 'actor'
        elif p.get('teammate', False):
            role = 'teammate'
        else:
            role = 'opponent'

        players.append({'x': px, 'y': py, 'role': role})

    if not has_keeper:
        players.append({'x': KEEPER_DEFAULT_X, 'y': KEEPER_DEFAULT_Y, 'role': 'keeper'})

    return players


def build_node_features(players, shot_x, shot_y, keeper_visible):
    """
    Build node feature tensor and return actor index.

    Feature layout per node:
        [x_norm, y_norm,
         is_shooter, is_teammate, is_opponent, is_keeper,
         distance_to_goal, distance_to_shooter, angle_to_goal]

    Returns:
        x: torch.FloatTensor [num_nodes, 9]
        actor_idx: int | None
    """
    features = []
    actor_idx = None

    for i, p in enumerate(players):
        px, py = p['x'], p['y']
        role = p['role']
        x_norm = px / PITCH_LENGTH
        y_norm = py / PITCH_WIDTH

        is_shooter = 1.0 if role == 'actor' else 0.0
        is_teammate = 1.0 if role == 'teammate' else 0.0
        is_opponent = 1.0 if role == 'opponent' else 0.0
        is_keeper = 1.0 if role == 'keeper' else 0.0

        dist_goal = compute_distance_to_goal(px, py)
        angle_goal = compute_angle_to_goal(px, py)
        dist_actor = np.sqrt((px - shot_x) ** 2 + (py - shot_y) ** 2)

        features.append([
            x_norm,
            y_norm,
            is_shooter,
            is_teammate,
            is_opponent,
            is_keeper,
            dist_goal,
            dist_actor,
            angle_goal,
        ])

        if role == 'actor':
            actor_idx = i

    x = torch.tensor(features, dtype=torch.float)
    return x, actor_idx
