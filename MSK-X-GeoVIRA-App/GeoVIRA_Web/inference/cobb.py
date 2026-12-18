"""Exact inference definitions retained from the original cobb experiment."""
from __future__ import annotations
from itertools import combinations
import math
import numpy as np
import torch
from torch import nn
from .geometry import GeometryAttentionEncoder
TARGETS = ('Cobb',)
POINT_COUNT = 8


def predicted_relational_features(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Paper GAE features with a defined encoding for coincident predictions.

    GT endpoints are non-degenerate, but two independently decoded HIH peaks can
    coincide.  Such edges retain zero distance and receive zero orientation;
    triplets containing a zero vector receive the neutral ``(0, 0)`` encoding.
    Every non-degenerate value is identical to ``geomed.features.relational_features``.
    """
    points = np.asarray(points, dtype=np.float32)
    if points.shape != (POINT_COUNT, 2) or not np.isfinite(points).all():
        raise ValueError(f"predicted AASCE selected points must have shape ({POINT_COUNT},2)")
    edge_index = list(combinations(range(POINT_COUNT), 2))
    distances = np.asarray([
        np.linalg.norm(points[right] - points[left]) for left, right in edge_index
    ], dtype=np.float32)
    positive = distances[distances > 1e-6]
    maximum = float(distances.max()) if len(positive) else 1.0
    median = float(np.median(distances))
    if median <= 1e-6:
        median = float(np.median(positive)) if len(positive) else 1.0

    edge_rows = []
    adjacency = {index: [] for index in range(POINT_COUNT)}
    for distance, (left, right) in zip(distances, edge_index):
        adjacency[left].append(right)
        adjacency[right].append(left)
        if distance <= 1e-6:
            edge_rows.append([0.0, 0.0, 0.0, 0.0])
            continue
        dx, dy = points[right] - points[left]
        theta = math.atan2(float(dy), float(dx))
        edge_rows.append([
            float(distance / maximum),
            math.log(float(distance / median) + 1e-6),
            math.cos(theta),
            math.sin(theta),
        ])

    triplets = []
    for center in range(POINT_COUNT):
        for left, right in combinations(sorted(adjacency[center]), 2):
            first = points[left] - points[center]
            second = points[right] - points[center]
            denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
            if denominator <= 1e-12:
                triplets.append([0.0, 0.0])
                continue
            cosine = float(np.clip(np.dot(first, second) / denominator, -1.0, 1.0))
            triplets.append([cosine, math.sqrt(max(0.0, 1.0 - cosine * cosine))])
    edges = np.asarray(edge_rows, dtype=np.float32)
    relational = np.concatenate([edges.reshape(-1), np.asarray(triplets).reshape(-1)])
    return relational.astype(np.float32), edges


class JointRegressionHead(nn.Sequential):
    """The same MLP head is used after every 64-d model representation."""

    def __init__(self, representation_dim: int = 64):
        super().__init__(
            nn.LayerNorm(representation_dim),
            nn.Linear(representation_dim, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, len(TARGETS)),
        )


class JointGAE(nn.Module):
    """The paper's edge-attention/triplet GAE with a single Cobb head."""

    def __init__(self, relational_dim: int, number_of_edges: int):
        super().__init__()
        self.encoder = GeometryAttentionEncoder(
            relational_dim, number_of_edges, output_dim=64,
        )
        self.head = JointRegressionHead()

    def forward(self, coordinates, relational, edges):
        del coordinates
        return self.head(self.encoder(relational, edges))
