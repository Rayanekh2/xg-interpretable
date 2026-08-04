import torch
from torch_geometric.data import Data

from .graph_edges import build_edges
from .graph_features import build_node_features, parse_players


def build_graph(
    freeze_frame,
    shot_x,
    shot_y,
    keeper_visible,
    goal,
    # metadata
    shot_id=None,
    match_id=None,
    competition_id=None,
    k=5,
):
    """
    Build a PyTorch Geometric graph from a freeze_frame.

    Returns:
        torch_geometric.data.Data or None if invalid
    """
    players = parse_players(freeze_frame)
    if len(players) < 2:
        return None

    x, actor_idx = build_node_features(
        players=players,
        shot_x=shot_x,
        shot_y=shot_y,
        keeper_visible=keeper_visible,
    )

    edge_index = build_edges(players=players, actor_idx=actor_idx, k=k)
    if edge_index is None:
        return None

    data = Data(
        x=x.to(torch.float32),
        edge_index=edge_index.to(torch.long),
        y=torch.tensor([float(goal)], dtype=torch.float32),
    )
    data.shot_id = shot_id
    data.match_id = match_id
    data.competition_id = competition_id
    return data


def shots_to_graphs(df, k=5):
    """
    Convert a shots DataFrame into a list of PyG graphs.

    Args:
        df : DataFrame with columns freeze_frame, x, y, keeper_visible, goal
        k  : number of KNN neighbors

    Returns:
        graphs: list of torch_geometric.data.Data
    """
    graphs = []

    for _, row in df.iterrows():
        graph = build_graph(
            freeze_frame=row['freeze_frame'],
            shot_x=row['x'],
            shot_y=row['y'],
            keeper_visible=row['keeper_visible'],
            goal=row['goal'],
            shot_id=row.get('id'),
            match_id=row.get('match_id'),
            competition_id=row.get('competition_id'),
            k=k,
        )
        if graph is not None:
            graphs.append(graph)

    print(f"Graphs built    : {len(graphs)} / {len(df)}")
    print(f"Conversion rate : {len(graphs)/len(df)*100:.1f}%")
    return graphs


if __name__ == '__main__':
    fake_ff = [
        {'location': [100.4, 35.1], 'actor': True, 'teammate': True, 'keeper': False},
        {'location': [117.8, 39.1], 'actor': False, 'teammate': False, 'keeper': True},
        {'location': [105.2, 32.0], 'actor': False, 'teammate': False, 'keeper': False},
        {'location': [103.1, 38.5], 'actor': False, 'teammate': False, 'keeper': False},
        {'location': [98.7, 41.2], 'actor': False, 'teammate': True, 'keeper': False},
        {'location': [101.5, 29.3], 'actor': False, 'teammate': False, 'keeper': False},
    ]

    g = build_graph(
        fake_ff,
        shot_x=100.4,
        shot_y=35.1,
        keeper_visible=True,
        goal=1,
        shot_id="fake_shot_1",
        match_id=12345,
        competition_id=55,
        k=3,
    )
    print(f"Nodes    : {g.num_nodes}")
    print(f"Edges    : {g.num_edges}")
    print(f"Features : {g.x.shape} -> {g.x.shape[1]} features per node")
    print("\nNode features:")
    print(g.x)
