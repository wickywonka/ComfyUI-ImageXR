"""Depth-processing helper for ImageXR.

Encapsulates the optional MoGe-driven edge-enhancement used on the warp path.
Separates the "is the normal available?" decision from stereo.py's hot path.
"""

from __future__ import annotations

import torch


def apply_normal_edge(edge_map: torch.Tensor, normal: torch.Tensor | None) -> torch.Tensor:
    """Blend per-pixel unit-normal energy into the warp edge map.

    `edge_map` (0..1-ish from _edge_suppress) is combined with the normal's
    3-component energy to keep sharp silhouette transitions without overwhelming
    the depth-gradient edge cue. `normal=None` keeps the input unchanged — the
    non-MoGe fallback path is byte-identical to the legacy behavior.
    """
    if normal is None:
        return edge_map
    nm = torch.sqrt(
        normal[..., 0].abs() ** 2 + normal[..., 1].abs() ** 2 + normal[..., 2].abs() ** 2
    ).clamp(0.0, 1.0)
    nm = nm / nm.mean().clamp(min=1e-6)
    return torch.clamp(edge_map * 0.85 + 0.3 * nm, 0.0, 1.0)
