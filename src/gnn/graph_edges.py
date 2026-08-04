import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors


def build_edges(players, actor_idx, k=5):
    """
    Build edge_index using KNN + shooter-to-all connections.

    Returns:
        edge_index: torch.LongTensor [2, num_edges]
    """
    n = len(players)
    positions = np.array([[p['x'], p['y']] for p in players])

    k_actual = min(k + 1, n)  # +1 because each node includes itself in KNN
    nbrs = NearestNeighbors(n_neighbors=k_actual).fit(positions)
    _, indices = nbrs.kneighbors(positions)

    edges = set()
    for i, neighbors in enumerate(indices):
        for j in neighbors:
            if i != j:
                edges.add((i, j))
                edges.add((j, i))

    if actor_idx is not None:
        for j in range(n):
            if j != actor_idx:
                edges.add((actor_idx, j))
                edges.add((j, actor_idx))

    if not edges:
        return None

    return torch.tensor(list(edges), dtype=torch.long).t().contiguous()
