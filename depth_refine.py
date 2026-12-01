"""Depth-processing helper for ImageXR.

Encapsulates the optional MoGe-driven edge-enhancement used on the warp path.
Separates the "is the normal available?" decision from stereo.py's hot path.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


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


def _gauss_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    r = max(1, int(3 * sigma))
    ax = torch.arange(-r, r + 1, device=x.device, dtype=torch.float32)
    k = torch.exp(-(ax * ax) / (2 * sigma * sigma))
    k = k / k.sum()
    pad = F.pad(x.view(1, 1, *x.shape), (r, r, r, r), mode="replicate")
    tmp = F.conv2d(pad, k.view(1, 1, 1, -1))
    return F.conv2d(tmp, k.view(1, 1, -1, 1))[0, 0]


def _poisson_integrate(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Frankot-Chellappa: solve ∇²z = ∂p/∂x + ∂q/∂y in the frequency domain.
    Returns relative depth with the constant (DC) drift removed."""
    h, w = p.shape
    div = (p - torch.roll(p, 1, dims=1)) + (q - torch.roll(q, 1, dims=0))
    wy = 2 * math.pi * torch.fft.fftfreq(h, device=p.device)
    wx = 2 * math.pi * torch.fft.fftfreq(w, device=p.device)
    denom = 2 * torch.cos(wy).view(-1, 1) + 2 * torch.cos(wx).view(1, -1) - 4
    denom[0, 0] = 1.0
    z = torch.fft.ifft2(torch.fft.fft2(div) / denom).real
    return z - z.mean()


def relief_from_normal(normal: torch.Tensor | None, mask: torch.Tensor | None = None,
                       nz_min: float = 0.2, hp_sigma: float = 4.0) -> torch.Tensor | None:
    """High-frequency surface relief reconstructed from per-pixel unit normals.

    The normal gives the depth gradient (p=-nx/nz, q=-ny/nz); Poisson integration
    recovers relative relief, then a high-pass keeps only surface curvature so it
    can be added to the model's base depth without introducing integration drift.
    Grazing pixels (|nz| < nz_min) are excluded. The result is normalized to unit
    std within the mask and zero outside it. None when normal is None.
    """
    if normal is None:
        return None
    n = torch.nan_to_num(normal)
    # Unit-length normals are expected; after nan_to_num + interpolation some
    # pixels carry mixed magnitudes. Re-normalize the full direction so the
    # Poisson integral receives real unit vectors on every valid pixel.
    norm = n.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    n = n / norm
    nz_raw = n[..., 2]
    nz_abs = nz_raw.abs().clamp(min=nz_min)
    nz = torch.where(nz_raw >= 0, nz_abs, -nz_abs)
    p = -n[..., 0] / nz
    q = -n[..., 1] / nz
    valid = nz_raw.abs() >= nz_min
    if mask is not None:
        valid = valid & mask.bool()
    p = torch.where(valid, p, torch.zeros_like(p))
    q = torch.where(valid, q, torch.zeros_like(q))
    relief = _poisson_integrate(p, q)
    detail = relief - _gauss_blur(relief, hp_sigma)
    if mask is not None:
        detail = detail * mask.float()
    vals = detail[mask.bool()] if mask is not None else detail.reshape(-1)
    scale = vals.std().clamp(min=1e-6) if vals.numel() > 0 else torch.ones((), device=detail.device)
    return detail / scale


def relief_from_depth(z: torch.Tensor, mask: torch.Tensor | None,
                      hp_sigma: float | None = None) -> torch.Tensor | None:
    """Subject relief as a high-pass of the subject-band normalized depth.

    The base depth stays global and continuous (no mask boundary), so adding
    this detail cannot create a silhouette cliff or jagged contour. The
    subject's narrow band is stretched to [0,1], high-passed to keep part-scale
    relief, and multiplied by a feathered mask so it fades to zero at the
    boundary. Amplitude is in subject-band units (not std-normalized).
    None when the mask is too small or the subject band is flat.
    """
    if mask is None:
        return None
    subj = mask.bool()
    if subj.sum().item() < 100:
        return None
    src = -torch.log(z.clamp(min=1e-3))
    vals = src[subj]
    if vals.numel() > (1 << 23):
        vals = vals[:: (vals.numel() + (1 << 23) - 1) // (1 << 23)]
    lo, hi = torch.quantile(vals, torch.tensor([0.01, 0.98], device=z.device))
    if hi - lo < 1e-4:
        return None
    d_s = (src - lo) / (hi - lo)
    h, w = z.shape
    sigma = hp_sigma if hp_sigma is not None else max(3.0, min(h, w) / 32.0)
    # Masked normalized blur: borrow only from subject pixels so the amplified
    # background extrapolation never leaks into the relief at the boundary.
    m = subj.float()
    blur_s = _gauss_blur(d_s * m, sigma) / _gauss_blur(m, sigma).clamp(min=1e-4)
    detail = (d_s - blur_s) * m
    feather = _gauss_blur(m, 2.0).clamp(0.0, 1.0)
    return detail * feather
