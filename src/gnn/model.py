import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool


class XGPredictor(nn.Module):
    """
    GATv2-based xG predictor.

    Architecture:
        num_layers × GATv2Conv → BN → ELU → Dropout
        Global pooling (mean ‖ max)
        MLP head → scalar logit

    The last GATv2 layer can return per-edge attention weights
    (return_attention=True) for interpretability analysis.
    """

    def __init__(
        self,
        in_channels: int = 9,
        hidden_channels: int = 64,
        heads: int = 4,
        num_layers: int = 3,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.dropout = dropout
        self.num_layers = num_layers

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        # Layer 0: in_channels → hidden_channels * heads
        self.convs.append(
            GATv2Conv(in_channels, hidden_channels, heads=heads, concat=True, dropout=dropout)
        )
        self.norms.append(nn.BatchNorm1d(hidden_channels * heads))

        # Layers 1..num_layers-1: hidden_channels * heads → hidden_channels * heads
        for _ in range(num_layers - 1):
            self.convs.append(
                GATv2Conv(
                    hidden_channels * heads, hidden_channels,
                    heads=heads, concat=True, dropout=dropout,
                )
            )
            self.norms.append(nn.BatchNorm1d(hidden_channels * heads))

        # mean ‖ max pooling
        pool_dim = hidden_channels * heads * 2

        self.head = nn.Sequential(
            nn.Linear(pool_dim, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 1),
        )

    def forward(self, x, edge_index, batch, return_attention: bool = False):
        """
        Args:
            x            : node features [N, in_channels]
            edge_index   : graph connectivity [2, E]
            batch        : node-to-graph assignment [N]
            return_attention : if True, also return (edge_index, alpha) from the
                               last layer for interpretability

        Returns:
            logits [B]   (+ attention tuple if return_attention=True)
        """
        last = self.num_layers - 1
        attention_out = None

        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            if return_attention and i == last:
                x, attention_out = conv(x, edge_index, return_attention_weights=True)
            else:
                x = conv(x, edge_index)
            x = norm(x)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        # Global readout: mean ‖ max pooling
        x = torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=-1)

        logits = self.head(x).squeeze(-1)

        if return_attention:
            return logits, attention_out
        return logits

    @torch.no_grad()
    def predict_proba(self, x, edge_index, batch):
        """Convenience method — returns probabilities in [0, 1]."""
        self.eval()
        return torch.sigmoid(self.forward(x, edge_index, batch))
