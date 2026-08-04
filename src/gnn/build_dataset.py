from pathlib import Path
import sys

import torch
import pandas as pd

try:
    # Preferred when executed as module: python -m src.gnn.build_dataset
    from .graph_builder import shots_to_graphs
except ImportError:
    # Fallback when executed directly as script: python src/gnn/build_dataset.py
    from graph_builder import shots_to_graphs


def _find_input_pickle() -> Path | None:
    candidates = [
        Path('shots_360_with_frames.pkl'),
        Path('data/shots_360_with_frames.pkl'),
        Path('data/processed/shots_360_with_frames.pkl'),
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def _compute_stats(graphs):
    num_graphs = len(graphs)
    if num_graphs == 0:
        return {
            'num_graphs': 0,
            'avg_nodes': 0.0,
            'min_nodes': 0,
            'max_nodes': 0,
            'avg_edges': 0.0,
            'min_edges': 0,
            'max_edges': 0,
            'positive_rate': 0.0,
            'graphs_lt3_nodes': 0,
        }

    nodes = [g.num_nodes for g in graphs]
    edges = [g.num_edges for g in graphs]
    avg_nodes = sum(nodes) / num_graphs
    avg_edges = sum(edges) / num_graphs
    positive_rate = float(torch.stack([g.y for g in graphs]).mean().item())
    graphs_lt3_nodes = sum(1 for n in nodes if n < 3)

    return {
        'num_graphs': num_graphs,
        'avg_nodes': avg_nodes,
        'min_nodes': min(nodes),
        'max_nodes': max(nodes),
        'avg_edges': avg_edges,
        'min_edges': min(edges),
        'max_edges': max(edges),
        'positive_rate': positive_rate,
        'graphs_lt3_nodes': graphs_lt3_nodes,
    }


def _read_pickle_compat(input_path: Path):
    """
    Read pickle with a compatibility fallback for NumPy module path changes
    between versions (e.g. numpy._core.* vs numpy.core.*).
    """
    try:
        return pd.read_pickle(input_path)
    except ModuleNotFoundError as exc:
        if 'numpy._core' not in str(exc):
            raise

        # Compatibility alias when pickle was serialized with newer NumPy internals.
        import numpy.core as np_core
        import numpy.core.numeric as np_numeric

        sys.modules.setdefault('numpy._core', np_core)
        sys.modules.setdefault('numpy._core.numeric', np_numeric)
        return pd.read_pickle(input_path)


def main(k=5):
    input_path = _find_input_pickle()
    if input_path is None:
        raise FileNotFoundError(
            'Could not find shots_360_with_frames.pkl in: '
            'project root, data/, or data/processed/.'
        )

    print(f'Loading dataset: {input_path}')
    df = _read_pickle_compat(input_path)

    required_cols = {'freeze_frame', 'x', 'y', 'keeper_visible', 'goal'}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')

    graphs = shots_to_graphs(df, k=k)

    output_dir = Path('data/processed')
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f'graphs_k{k}.pt'

    torch.save(graphs, output_path)
    print(f'Saved graphs to: {output_path}')

    stats = _compute_stats(graphs)
    print('\nSanity checks')
    print(f"- number of graphs: {stats['num_graphs']}")
    print(
        f"- nodes (avg/min/max): "
        f"{stats['avg_nodes']:.2f} / {stats['min_nodes']} / {stats['max_nodes']}"
    )
    print(
        f"- edges (avg/min/max): "
        f"{stats['avg_edges']:.2f} / {stats['min_edges']} / {stats['max_edges']}"
    )
    print(f"- positive rate (mean y): {stats['positive_rate']:.4f}")
    print(f"- graphs with <3 nodes: {stats['graphs_lt3_nodes']}")


if __name__ == '__main__':
    main(k=5)
