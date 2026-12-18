from __future__ import annotations
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .geometry import GeometryAttentionEncoder
PATCH_DIM=2048
ATTENTION_DIM=512
ATTENTION_HEADS=8
class MIICrossAttentionGAE(nn.Module):
    """Exact paper cross-attention: GAE query -> frozen MII patch tokens."""

    def __init__(
        self,
        relational_dim: int,
        number_of_edges: int,
        output_dim: int,
        patch_dim: int = PATCH_DIM,
        attention_dim: int = ATTENTION_DIM,
        heads: int = ATTENTION_HEADS,
    ):
        super().__init__()
        self.geometry_encoder = GeometryAttentionEncoder(
            relational_dim, number_of_edges, output_dim=64
        )
        self.patch_projection = nn.Linear(patch_dim, attention_dim)
        self.query_projection = nn.Linear(64, attention_dim)
        self.cross_attention = nn.MultiheadAttention(
            attention_dim, heads, dropout=0.1, batch_first=True
        )
        # This is Eq. (attn_fusion), not global-image concat fusion: the image
        # contribution is first selected by geometry-conditioned attention.
        self.head = nn.Sequential(
            nn.LayerNorm(attention_dim + 64),
            nn.Linear(attention_dim + 64, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, output_dim),
        )

    def forward(
        self,
        relational: torch.Tensor,
        edges: torch.Tensor,
        patches: torch.Tensor,
        return_attention: bool = False,
    ):
        geometry = self.geometry_encoder(relational, edges)
        normalized_patches = nn.functional.normalize(patches.float(), dim=-1)
        keys_values = self.patch_projection(normalized_patches)
        query = self.query_projection(geometry).unsqueeze(1)
        attended, raw_weights = self.cross_attention(
            query,
            keys_values,
            keys_values,
            need_weights=return_attention,
            average_attn_weights=False,
        )
        prediction = self.head(
            torch.cat((attended.squeeze(1), geometry), dim=1)
        )
        if not return_attention:
            return prediction
        weights = raw_weights.mean(dim=1).squeeze(1)
        return prediction, weights
