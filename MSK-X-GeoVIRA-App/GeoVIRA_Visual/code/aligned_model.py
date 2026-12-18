from __future__ import annotations
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .geometry import GeometryAttentionEncoder
from PIL import Image, ImageOps
from . import foot_geometry, cobb_geometry
SPATIAL_CHANNELS=2048
LETTERBOX_SIZE=224
AXIS_SAMPLES=16
AXIS_EDGE_INDICES=(0,9,14)
ALIGNMENT_DIM=32
ENDPLATE_EDGE_INDICES=((0,13),(22,27))
MINIMUM_VALID_SAMPLES=4
DEGENERATE_DIRECTION_EPSILON_PX=1e-6
CONDITIONS=("axis_aligned_matched",)
EXTERNAL_CONDITIONS=()
def letterbox_with_mapping(image: Image.Image, size: int = LETTERBOX_SIZE):
    """Return the exact existing black letterbox plus original->canvas mapping."""
    width, height = image.size
    contained = ImageOps.contain(image, (size, size), Image.Resampling.BILINEAR)
    pad_x = (size - contained.width) // 2
    pad_y = (size - contained.height) // 2
    canvas = Image.new("RGB", (size, size), color=0)
    canvas.paste(contained, (pad_x, pad_y))
    mapping = np.asarray([
        contained.width / float(width), contained.height / float(height),
        float(pad_x), float(pad_y),
    ], dtype=np.float32)
    return canvas, mapping

def spatial_forward(image_encoder: nn.Module, pixels: torch.Tensor):
    """Expose DaViT's final token grid immediately before global average pooling."""
    x = pixels
    spatial_size = (x.size(2), x.size(3))
    for convolution, block in zip(image_encoder.convs, image_encoder.blocks):
        x, spatial_size = convolution(x, spatial_size)
        x, spatial_size = block(x, spatial_size)
    if x.ndim != 3 or x.shape[-1] != SPATIAL_CHANNELS:
        raise ValueError(f"unexpected MedImageInsight spatial token shape: {tuple(x.shape)}")
    height, width = int(spatial_size[0]), int(spatial_size[1])
    if height * width != x.shape[1]:
        raise ValueError(f"spatial metadata {spatial_size} disagrees with {x.shape[1]} tokens")
    return x, (height, width)

def sample_axis_tokens(spatial_tokens: torch.Tensor, spatial_size: tuple[int, int],
                       predicted_points: np.ndarray, mappings: np.ndarray) -> torch.Tensor:
    """Bilinearly sample 16 points on each predicted clinical axis."""
    batch, _, channels = spatial_tokens.shape
    height, width = spatial_size
    feature_map = spatial_tokens.transpose(1, 2).reshape(batch, channels, height, width)
    # Clone because torch.as_tensor may share memory with the cached NumPy
    # predictions; the mapping below must never mutate the HIH archive array.
    points = torch.as_tensor(predicted_points, dtype=torch.float32,
                             device=feature_map.device).clone().reshape(batch, 3, 2, 2)
    mapping = torch.as_tensor(mappings, dtype=torch.float32, device=feature_map.device)
    points[..., 0] = points[..., 0] * mapping[:, None, None, 0] + mapping[:, None, None, 2]
    points[..., 1] = points[..., 1] * mapping[:, None, None, 1] + mapping[:, None, None, 3]

    fractions = torch.linspace(0.0, 1.0, AXIS_SAMPLES, device=feature_map.device)
    samples = (
        points[:, :, 0, None, :] * (1.0 - fractions[None, None, :, None]) +
        points[:, :, 1, None, :] * fractions[None, None, :, None]
    )
    # Coordinates refer to the exact 224 canvas fed to the released preprocessing.
    # align_corners=False maps normalized pixel-center coordinates consistently
    # across the 480-pixel encoder input and its 15x15 final feature map.
    # A coordinate may lie between the final pixel centre (223) and the right
    # image boundary (224).  Under align_corners=False that legitimately maps
    # to a grid value slightly above 1 and padding_mode="border" samples the
    # final feature cell.  Validate against the continuous canvas extent, not
    # the feature-centre interval [-1, 1].
    if torch.any(samples < -1e-4) or torch.any(samples >= LETTERBOX_SIZE + 1e-4):
        minimum = float(samples.min().item())
        maximum = float(samples.max().item())
        raise ValueError(
            f"predicted axis lies outside the {LETTERBOX_SIZE}px letterbox: "
            f"range=[{minimum:.6f}, {maximum:.6f}]"
        )
    grid = torch.empty_like(samples)
    grid[..., 0] = 2.0 * (samples[..., 0] + 0.5) / LETTERBOX_SIZE - 1.0
    grid[..., 1] = 2.0 * (samples[..., 1] + 0.5) / LETTERBOX_SIZE - 1.0
    sampled = F.grid_sample(
        feature_map.float(), grid, mode="bilinear", padding_mode="border",
        align_corners=False,
    )  # B,C,3,16
    return sampled.mean(dim=-1).transpose(1, 2)

class AxisAlignedGAE(nn.Module):
    """Unchanged GAE plus shared small edge--axis visual alignment modules."""
    def __init__(self, relational_dim: int, number_of_edges: int,
                 visual_dim: int = SPATIAL_CHANNELS, alignment_dim: int = 32):
        super().__init__()
        self.gae = GeometryAttentionEncoder(
            relational_dim, number_of_edges, output_dim=64
        )
        self.geo_projector = nn.Sequential(
            nn.LayerNorm(4), nn.Linear(4, alignment_dim), nn.GELU()
        )
        self.visual_projector = nn.Sequential(
            nn.LayerNorm(visual_dim), nn.Linear(visual_dim, alignment_dim), nn.GELU()
        )
        self.alignment = nn.Sequential(
            nn.LayerNorm(2 * alignment_dim),
            nn.Linear(2 * alignment_dim, alignment_dim), nn.GELU(),
        )
        self.head = foot_geometry.JointRegressionHead(64 + 3 * alignment_dim)

    def forward(self, relational, edges, axis_visual, condition: str):
        # ``axis_aligned_image_shuffled`` is trained by the focused external
        # control script.  Its tensor layout is identical to matched: only the
        # case row supplying the already-extracted visual tokens is permuted.
        if condition not in CONDITIONS + EXTERNAL_CONDITIONS:
            raise ValueError(condition)
        geometry = self.gae(relational, edges)
        axis_edges = edges[:, AXIS_EDGE_INDICES, :]
        geo_tokens = self.geo_projector(axis_edges)
        visual_tokens = self.visual_projector(axis_visual)
        aligned = self.alignment(torch.cat([geo_tokens, visual_tokens], dim=-1))
        return self.head(torch.cat([geometry, aligned.flatten(1)], dim=1))

def exact_reference_lines(selected: np.ndarray) -> np.ndarray:
    """Return lines exactly equivalent to the repository Cobb directions.

    For corners [p0,p1,p2,p3], the repository uses
    .5*((p1-p0)+(p3-p2)), which is exactly the direction from midpoint(p0,p2)
    to midpoint(p1,p3).  This is not replaced by either individual endplate.
    """
    points = np.asarray(selected, dtype=np.float32)
    if points.shape != (8, 2) or not np.isfinite(points).all():
        raise ValueError("Auto-EV selected geometry must be finite L8")
    vertebrae = points.reshape(2, 4, 2)
    return np.stack([
        np.stack(((v[0] + v[2]) * 0.5, (v[1] + v[3]) * 0.5))
        for v in vertebrae
    ]).astype(np.float32)

def sample_lines(feature_tokens: torch.Tensor, spatial_size: tuple[int, int],
                 lines_original: np.ndarray, mappings: np.ndarray):
    """Mean-pool frozen features along the two predicted reference lines."""
    batch, _, channels = feature_tokens.shape
    height, width = spatial_size
    feature_map = feature_tokens.transpose(1, 2).reshape(batch, channels, height, width)
    lines = torch.as_tensor(lines_original, dtype=torch.float32, device=feature_map.device).clone()
    mapping = torch.as_tensor(mappings, dtype=torch.float32, device=feature_map.device)
    lines[..., 0] = lines[..., 0] * mapping[:, None, None, 0] + mapping[:, None, None, 2]
    lines[..., 1] = lines[..., 1] * mapping[:, None, None, 1] + mapping[:, None, None, 3]
    length = torch.linalg.vector_norm(lines[:, :, 1] - lines[:, :, 0], dim=-1)
    nondegenerate = length > DEGENERATE_DIRECTION_EPSILON_PX
    fractions = torch.linspace(0.0, 1.0, AXIS_SAMPLES, device=feature_map.device)
    samples = (lines[:, :, 0, None] * (1.0 - fractions[None, None, :, None])
               + lines[:, :, 1, None] * fractions[None, None, :, None])
    valid = torch.logical_and(samples >= 0.0, samples < float(LETTERBOX_SIZE)).all(dim=-1)
    valid_count = valid.sum(dim=-1)
    reliable = nondegenerate & (valid_count >= MINIMUM_VALID_SAMPLES)
    diagnostic_count = torch.where(nondegenerate, valid_count, torch.zeros_like(valid_count))
    safe_samples = torch.where(valid[..., None], samples, torch.zeros_like(samples))
    grid = torch.empty_like(safe_samples)
    grid[..., 0] = 2.0 * (safe_samples[..., 0] + 0.5) / LETTERBOX_SIZE - 1.0
    grid[..., 1] = 2.0 * (safe_samples[..., 1] + 0.5) / LETTERBOX_SIZE - 1.0
    sampled = F.grid_sample(feature_map.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
    weights = valid[:, None].to(sampled.dtype)
    pooled = (sampled * weights).sum(dim=-1) / valid_count.clamp_min(1)[:, None]
    pooled = torch.where(reliable[..., None], pooled.transpose(1, 2), torch.zeros_like(pooled.transpose(1, 2)))
    diagnostics = {
        "line_length_letterbox_px": length.cpu().numpy(),
        "plus_valid_count": valid_count.cpu().numpy(),
        "minus_valid_count": np.full(tuple(length.shape), -1, dtype=np.int64),
        "selected_direction": torch.zeros_like(length).cpu().numpy(),
        "selected_valid_count": diagnostic_count.cpu().numpy(),
        "selected_valid_fraction": (diagnostic_count.float() / AXIS_SAMPLES).cpu().numpy(),
        "invalid": (~reliable).cpu().numpy(),
    }
    return pooled, diagnostics

class CobbLineAlignedGAE(nn.Module):
    def __init__(self, relational_dim: int, number_of_edges: int):
        super().__init__()
        self.gae = GeometryAttentionEncoder(relational_dim, number_of_edges, output_dim=64)
        self.geo_projector = nn.Sequential(nn.LayerNorm(4), nn.Linear(4, ALIGNMENT_DIM), nn.GELU())
        self.visual_projector = nn.Sequential(nn.LayerNorm(SPATIAL_CHANNELS), nn.Linear(SPATIAL_CHANNELS, ALIGNMENT_DIM), nn.GELU())
        self.alignment = nn.Sequential(nn.LayerNorm(2*ALIGNMENT_DIM), nn.Linear(2*ALIGNMENT_DIM, ALIGNMENT_DIM), nn.GELU())
        self.head = cobb_geometry.JointRegressionHead(64 + 2*ALIGNMENT_DIM)
    def forward(self, relational, edges, visual):
        geometry = self.gae(relational, edges)
        primitive = torch.stack([
            edges[:, list(pair)].mean(dim=1) for pair in ENDPLATE_EDGE_INDICES
        ], dim=1)
        h = self.alignment(torch.cat((self.geo_projector(primitive), self.visual_projector(visual)), dim=-1))
        return self.head(torch.cat((geometry, h.flatten(1)), dim=1))
