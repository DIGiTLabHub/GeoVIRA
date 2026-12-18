from __future__ import annotations
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .geometry import GeometryAttentionEncoder
class GAEFrozenVisionFusion(nn.Module):
    """Unchanged paper GAE concatenated with a frozen normalized image vector."""

    def __init__(self, relational_dim: int, number_of_edges: int,
                 output_dim: int, image_dim: int = 512):
        super().__init__()
        self.geometry_encoder = GeometryAttentionEncoder(
            relational_dim, number_of_edges, output_dim=64,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(64 + image_dim),
            nn.Linear(64 + image_dim, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, output_dim),
        )

    def forward(self, relational, edges, image_features):
        geometry = self.geometry_encoder(relational, edges)
        image = nn.functional.normalize(image_features.float(), dim=-1)
        return self.head(torch.cat([geometry, image], dim=1))
