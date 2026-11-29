"""Depth-processing helper for ImageXR.

Encapsulates the optional MoGe-driven edge-enhancement used on the warp path.
Separates the "is the normal available?" decision from stereo.py's hot path.
"""

from __future__ import annotations

import torch


def _smoothstep(x: torch.Tensor, e0: float, e1: float) -> torch.Tensor:
    t = ((x - e0) / max(e1 - e0, 1e-8)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _grad_p90(g: torch.Tensor):
    """Robust 90th percentile of the nonzero gradient, subsampled above the
    torch.quantile input cap. None when there is no meaningful edge energy."""
    nz = g[g > 1e-4]
    if nz.numel() < 100:
        return None
    if nz.numel() > (1 << 23):
        nz = nz[:: (nz.numel() + (1 << 23) - 1) // (1 << 23)]
    return torch.quantile(nz, 0.90)


def apply_normal_edge(edge_map: torch.Tensor, normal: torch.Tensor | None) -> torch.Tensor:
    """Blend normal-direction discontinuity into the warp edge map.

    A unit normal's magnitude is 1 everywhere and carries no edge information;
    the cue is where the direction changes between neighbours. The normal-
    gradient edge is combined with the depth-gradient edge via max, so a flat
    normal field leaves edge_map unchanged (no uniform bias). `normal=None`
    returns the input unchanged.
    """
    if normal is None:
        return edge_map
    n = torch.nan_to_num(normal)
    gx = (n[:, 1:] - n[:, :-1]).abs().sum(-1)
    gy = (n[1:, :] - n[:-1, :]).abs().sum(-1)
    g = torch.zeros_like(edge_map)
    g[:, :-1] += gx
    g[:, 1:] += gx
    g[:-1, :] += gy
    g[1:, :] += gy
    p90 = _grad_p90(g)
    if p90 is None:
        return edge_map
    ne = _smoothstep(g / max(float(p90), 1e-6), 0.35, 0.85)
    return torch.maximum(edge_map, ne).clamp(0.0, 1.0)
