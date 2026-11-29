from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    from .depth_refine import apply_normal_edge
    from .depth_process import prepare_depth
except ImportError:
    # 直接 import stereo 时（无父包），使用顶层模块。
    from depth_refine import apply_normal_edge
    from depth_process import prepare_depth

MIN_DEPTH_M = 0.02

# 整体推深：range 扩充后、warp 前，把所有归一化深度值平移 -DEPTH_PUSH_BACK。
# 屏幕平面不动（convergence 不变），整体内容稍微向里推——让图像略贴近屏幕平面后方，
# 同时保留足够的近端 pop-out 幅度。隐藏的固定值，不暴露为节点输入。
DEPTH_PUSH_BACK = 0.05

# 总深度范围扩充：在收敛平面（屏幕平面）上把深度分布拉宽——近距离（pop-out）扩充、
# 中距离保持 slope 1（不拉伸），远距离按更激进的斜率拉远。屏幕平面位置不变。
# 隐藏常量，不暴露为节点输入。
# 中距离保护带半径（归一化单位）：conv 以下 0.20 内 slope = 1，超出后以 FAR 拉远。
DEPTH_EXPAND_BAND = 0.20
# 平滑带宽：带边缘处的斜率从 1 到 FAR 用平滑阶梯过渡，避免可见断层。
DEPTH_EXPAND_BLEND = 0.10
# 近距离 pop-out 斜率：d > conv 时实际斜率为该值。
DEPTH_EXPAND_NEAR = 5.0
# 远距离扩充因子：超出保护带后的斜率。
DEPTH_EXPAND_FAR = 2.0


# 主体增强档位：low 为当前（历史）参数。medium/high 按档位递增增益。
SUBJECT_ENHANCE_PRESETS = {
    "low":    {"stretch_out_lo": 0.35, "stretch_out_hi": 1.0, "stretch_gain": 1.40,
               "bump_amp": 0.30, "bump_lo_ref": 0.35},
    "medium": {"stretch_out_lo": 0.30, "stretch_out_hi": 1.0, "stretch_gain": 1.75,
               "bump_amp": 0.40, "bump_lo_ref": 0.30},
    "high":   {"stretch_out_lo": 0.25, "stretch_out_hi": 1.0, "stretch_gain": 2.00,
               "bump_amp": 0.50, "bump_lo_ref": 0.28},
}
SUBJECT_ENHANCE_TIERS = ("low", "medium", "high", "off")


def subject_enhance_preset(value):
    """Normalize a subject-enhancement setting to (tier, preset-dict).

    Accepts "low"/"medium"/"high"/"off" and the legacy boolean (True -> "low",
    False -> "off"). Returns ("low"|"medium"|"high"|"off", preset-dict|None);
    the preset is None when the tier is off. Unknown values fall back to "low"
    so a hand-edited workflow still renders.
    """
    if isinstance(value, bool):
        tier = "low" if value else "off"
    else:
        v = str(value).strip().lower()
        if v in ("off", "false", "0", "no", "none"):
            tier = "off"
        elif v in SUBJECT_ENHANCE_PRESETS:
            tier = v
        else:
            tier = "low"
    return tier, (SUBJECT_ENHANCE_PRESETS[tier] if tier != "off" else None)


def _smoothstep(x: torch.Tensor, e0: float, e1: float) -> torch.Tensor:
    t = ((x - e0) / max(e1 - e0, 1e-8)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _depth_curve(z: torch.Tensor, curve: str) -> torch.Tensor:
    """Map metric depth to a source field with a chosen curve.

    "log" (default) and "inverse" (1/z) both make larger = nearer; "linear" (raw depth) keeps larger = farther.
    Inverse approximates true parallax; log spreads the near/far transition more evenly.
    """
    if curve == "inverse":
        return 1.0 / z
    if curve == "log":
        return -torch.log(z)
    return z


def _percentile_depth(z: torch.Tensor, curve: str = "log") -> torch.Tensor:
    """Normalize (clamped) metric depth to [0,1], 1=near 0=far, robust to sky.

    1%-98% percentile stretch over the whole image: flat scenes collapse to ~0.5
    (no parallax), outliers/sky don't compress the subject. Statistics stay
    global so the background keeps its own depth gradient; the subject's
    interior is strengthened by _local_subject_stretch instead.
    """
    src = _depth_curve(z, curve)
    flat = src.flatten()
    lo, hi = torch.quantile(flat, torch.tensor([0.01, 0.98], device=z.device))
    if hi - lo < 1e-4:
        return torch.full_like(z, 0.5)
    if curve == "linear":
        d = (hi - src) / (hi - lo)        # larger src = farther
    else:
        d = (src - lo) / (hi - lo)        # larger src = nearer
    return d.clamp_(0.0, 1.0)


# 整体范围拉伸：全图 normalized d∈[0,1] 的斜率随近端增大（远端 0.5x → 近端 1.5x）。
# 隐藏常量，不暴露为节点输入。越近的深度差越被加宽。
OVERALL_STRETCH_GAIN = 2.0

def _overall_stretch(d: torch.Tensor) -> torch.Tensor:
    """近端越大的斜率：out = (d + G * d^2 / 2) / (1 + G / 2)，
    d=0→0、d=1→1，斜率在 d=0 处为 1/(1+G/2)、d=1 处为 (1+G)/(1+G/2)（G 为模块常量 OVERALL_STRETCH_GAIN）。"""
    g = OVERALL_STRETCH_GAIN
    return (d + g * d * d * 0.5) / (1.0 + g * 0.5)


def _local_subject_stretch(d: torch.Tensor, fg: torch.Tensor | None = None, low_thresh: float = 0.5,
                         out_lo: float = 0.35, out_hi: float = 1.0,
                         gain: float = 1.40) -> torch.Tensor:
    """主体局部拉伸：近区域（normalized d > low_thresh）的深度梯度铺满
    [out_lo, out_hi]，并叠加以中位数为中心的增益曲线
    t' = 0.5 + (t - 0.5) * gain，放大主体内部差距；背景保持原值。

    frontal 人像主体的原始 normalized 差距很小（全景 percentile 会把整个
    人体压进 ~0.1 个量级），内部平移不足 2px，人脸看起来仍是平板。这里先把
    主体自己的 5%-95% 范围摊开到较宽的 [out_lo, out_hi]，再用增益曲线加强
    中部斜率。必须在 bilateral 平滑之前调用，让边缘过渡顺滑自然。
    """
    mask = fg.bool() if fg is not None else (d > low_thresh)
    if mask.sum().item() < 100:
        return d
    lo, hi = torch.quantile(d[mask], torch.tensor([0.05, 0.95], device=d.device))
    if hi - lo < 1e-4:
        return d
    t_base = ((d[mask] - lo) / (hi - lo)).clamp(0.0, 1.0)
    # Cap how many subject pixels lose their gradient to the hard [0,1] clip:
    # when the gain curve pushes more than ~35% of the subject past the bounds
    # (extreme gain on a compact subject), back the gain off until the tail
    # stays inside the envelope. Rare in practice; no effect for low/medium.
    gain_eff = gain
    t = 0.5 + (t_base - 0.5) * gain_eff
    for _ in range(4):
        clip_frac = ((t < 0.0) | (t > 1.0)).float().mean().item()
        if clip_frac <= 0.35 or gain_eff <= 0.5:
            break
        gain_eff *= 0.75
        t = 0.5 + (t_base - 0.5) * gain_eff
    t = t.clamp(0.0, 1.0)
    out = d.clone()
    # 主体内部完全展开拉伸，再以较软的过渡带融入背景，避免硬切断产生一环环断层。
    out[mask] = out_lo + (out_hi - out_lo) * t
    edge = _smoothstep(d, low_thresh - 0.02, low_thresh + 0.02)
    return d * (1.0 - edge) + out * edge


def _frontal_bump(d: torch.Tensor, fg: torch.Tensor | None = None, low_thresh: float = 0.5,
                  amp: float = 0.30, sigma_frac: float = 0.42,
                  lo_ref: float = 0.35) -> torch.Tensor:
    """frontal 人像凸起先验：在主体区域按椭圆高斯分布叠加一个向近端的 bump，
    放大面部/胸口这一带的深度差。bump 叠在内部扩展值上（d - lo_ref），让内部
    下限不变、中部幅度增强，而不是整体平移。

    横向中心取 depth 加权 mean x——当主体偏离画面中央时跟上主体近部，而不是
    固定 bbox 中间；纵向保持固定的 [0.32h] 面胸带，不随主体重心漂到肚子附近。

    属于 frontal 人像专用的几何先验——正面人像的原始 depth 梯度近似平坦，
    只靠数据拉伸难以让人脸读出 3D。必须在 bilateral 平滑之前调用。
    """
    mask = fg.bool() if fg is not None else (d > low_thresh)
    if mask.sum().item() < 100:
        return d
    ys, xs = torch.nonzero(mask, as_tuple=True)
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    h = y1 - y0 + 1
    w = x1 - x0 + 1
    # Frontal bump is a portrait-subject prior (face/chest relief). A subject
    # much wider than tall (landscape, vehicle, scene) would get a misplaced
    # bump; skip it there rather than invent relief that is not there.
    if w > h * 1.1:
        return d
    cy = float(y0 + 0.32 * h)
    ws = d[mask].detach()
    sum_w = ws.sum()
    if sum_w > 0:
        cx = float((ws * xs).sum() / sum_w)
    else:
        cx = (x0 + x1) * 0.5
    sy = sigma_frac * h
    sx = sigma_frac * w
    yy = torch.arange(d.shape[0], device=d.device, dtype=torch.float32).view(-1, 1)
    xx = torch.arange(d.shape[1], device=d.device, dtype=torch.float32).view(1, -1)
    bump = amp * torch.exp(-((xx - cx) ** 2 / (2 * sx ** 2) + (yy - cy) ** 2 / (2 * sy ** 2)))
    out = d.clone()
    out[mask] = d[mask] + (d[mask] - lo_ref) * bump[mask]
    return out.clamp(min=0.0)


def auto_max_depth_m(depth: torch.Tensor) -> float:
    """Far reference (sky/void clamp) derived from the depth's own far tail."""
    finite = depth[torch.isfinite(depth)]
    if finite.numel() < 100:
        return 60.0
    far = float(torch.quantile(finite, 0.99))
    return min(max(far, 1.0), 500.0)


def _subject_median(d: torch.Tensor, fg: torch.Tensor | None = None) -> float:
    """Screen-plane depth (0=far, 1=near) for an already-normalized depth map:
    the median depth over the foreground region (explicit foreground mask when
    given, else d > 0.5). Falls back to the overall 20th percentile when no
    foreground is detected."""
    subj = fg.bool() if fg is not None else (d > 0.5)
    if subj.sum().item() < 100:
        return float(torch.quantile(d.flatten(), 0.20))
    # Clamp to a sane ceiling: on saturated scenes the enhanced subject depth
    # stacks at the top of the range (median -> 1.0), which would flatten the
    # whole subject to a single plane at the max. The screen plane must stay
    # inside the subject's sane depth band.
    return min(float(torch.quantile(d[subj], 0.50)), 0.95)


def auto_convergence(depth: torch.Tensor, max_depth_m: float, fg: torch.Tensor | None = None,
                     depth_curve: str = "log") -> float:
    """Screen-plane depth (0=far, 1=near) derived from raw metric depth: the
    median normalized depth of the foreground region. Kept for callers/tests
    that need a convergence value from the un-enhanced depth; the synthesis
    pipeline computes convergence on the final, post-enhancement depth."""
    z = torch.where(torch.isfinite(depth), depth, torch.full_like(depth, max_depth_m))
    z = z.clamp(min=MIN_DEPTH_M, max=max_depth_m)
    d = _percentile_depth(z, depth_curve)
    return _subject_median(d, fg)



def _chunk_rows(h: int, w: int, budget_pixels: int = 1 << 20, minimum: int = 16) -> int:
    """Rows per processing block, targeting ~`budget_pixels` output columns per
    block. Small images collapse to a single block (the original fully-vectorised
    path); large images stay bounded in memory."""
    return max(minimum, min(h, budget_pixels // max(w, 1)))


def _gaussian_blur(d: torch.Tensor, sigma: float = 2.0, kernel_size: int = 5) -> torch.Tensor:
    """5x5 Gaussian (σ=2 texels) over the bilateral depth.

    A single-texel depth step on a drawn outline makes the gather warp alternate
    between two source texels row by row, drawing comb teeth along every
    silhouette. A short ramp removes the alternation; the smooth photographic
    interior is essentially unchanged.
    """
    r = kernel_size // 2
    x = torch.arange(-r, r + 1, device=d.device, dtype=torch.float32)
    k = torch.exp(-(x * x) / (2.0 * sigma * sigma))
    k = k / k.sum()
    kernel = k.view(1, 1, -1, 1) @ k.view(1, 1, 1, -1)
    padded = F.pad(d.view(1, 1, *d.shape), (r, r, r, r), mode="replicate")
    out = F.conv2d(padded, kernel)
    return out[0, 0]


def _asym_bilateral(d: torch.Tensor, guide: torch.Tensor, sigma_r: float = 0.08,
                    chunk_rows: int | None = None, fg: torch.Tensor | None = None) -> torch.Tensor:
    """Edge-preserving depth refine that only borrows from FARTHER neighbours.

    Ported from the reference app's kBilateralFragment (asymmetric gate,
    Zhang & Tam 2005): a background pixel never inherits a foreground depth, so
    the near/far transition is pushed onto the background side where it also
    hides disocclusion. 5x5 diamond, RGB-guided, at depth resolution.

    When an explicit foreground mask is given, a foreground pixel only ever
    borrows from foreground neighbours, so the near/far transition stays on the
    background side instead of contracting the subject's contour toward the
    background. Without a mask no foreground prior exists and the asymmetric
    gate applies as before.

    Rows are independent; processing in chunks keeps peak memory bounded on
    large images without changing any per-row arithmetic.
    """
    h, w = d.shape
    device = d.device
    if chunk_rows is None:
        chunk_rows = _chunk_rows(h, w)
    sigma_s = 1.5
    inv_2ss = 1.0 / (2.0 * sigma_s * sigma_s)
    inv_2sr = 1.0 / (2.0 * sigma_r * sigma_r)
    asym_cut = 0.05

    ky, kx = torch.meshgrid(
        torch.arange(-2, 3, device=device), torch.arange(-2, 3, device=device),
        indexing="ij",
    )
    keep = (kx.abs() + ky.abs()) <= 2
    dy, dx = ky[keep].float(), kx[keep].float()
    off2 = (dx * dx + dy * dy)                       # (K,)

    # Gather neighbour depth and guide colour in the 2-px-padded space.
    pw = w + 4
    pad_d = F.pad(d.view(1, 1, h, w), (2, 2, 2, 2), mode="replicate")[0, 0].view(-1)
    pad_g = F.pad(guide.reshape(1, 3, h, w), (2, 2, 2, 2), mode="replicate")  # (1,3,h+4,w+4)
    fg_f = fg.bool().float() if fg is not None else None
    pad_fg = (F.pad(fg_f.view(1, 1, h, w), (2, 2, 2, 2), mode="replicate")[0, 0].view(-1)
              if fg_f is not None else None)
    pix = (torch.arange(w, device=device) + 2).view(1, w, 1) + dx.view(1, 1, -1)  # (1,w,K)

    out = torch.empty_like(d)
    for r0 in range(0, h, chunk_rows):
        r1 = min(r0 + chunk_rows, h)
        hb = r1 - r0
        py = (torch.arange(r0, r1, device=device) + 2).view(hb, 1, 1) + dy.view(1, 1, -1)  # (hb,1,K)
        idx = (py * pw + pix).long()                       # (hb,w,K)
        d_nb = pad_d[idx]                                  # (hb,w,K)
        g_nb = torch.stack([pad_g[0, c].view(-1)[idx] for c in range(3)], dim=-1)  # (hb,w,K,3)

        dd = d_nb.unsqueeze(-1) - d[r0:r1].view(hb, w, 1, 1)       # (hb,w,K,1); >0 = nearer neighbour
        # Asymmetric gate: drop NEARER neighbours (only borrow from farther ones).
        asym = 1.0 - _smoothstep(dd, 0.0, asym_cut)
        if fg_f is not None:
            # Foreground pixel borrows only from foreground neighbours; the
            # background side keeps the asymmetric (farther-only) gate so the
            # contour stays crisp and never contracts toward the background.
            is_fg = fg_f[r0:r1].view(hb, w, 1, 1) > 0.5
            nb_fg = pad_fg[idx].unsqueeze(-1) > 0.5
            asym = torch.where(is_fg, asym * nb_fg, asym)
        col_diff = guide[:, r0:r1].permute(1, 2, 0).reshape(hb, w, 1, 3) - g_nb  # (hb,w,K,3)
        wgt = asym * torch.exp(-off2.view(1, 1, -1, 1) * inv_2ss
                               - (col_diff * col_diff).sum(-1, keepdim=True) * inv_2sr)
        dsum = (wgt * d_nb.unsqueeze(-1)).sum(2)           # (hb,w,1)
        wsum = wgt.sum(2)
        out_b = torch.where(wsum > 1e-5, dsum / wsum.clamp(min=1e-8),
                            d[r0:r1].view(hb, w, 1)).view(hb, w)

        # Edge sharpen: where the local depth span is large, snap toward the local
        # near/far extremes (sigmoid) so silhouettes read crisp.
        dlo = d_nb.min(2).values
        dhi = d_nb.max(2).values
        span = (dhi - dlo).clamp(min=1e-5)
        edge_amt = _smoothstep(span, 0.08, 0.20)
        u = ((out_b - dlo) / span).clamp(0.0, 1.0)
        snapped = dlo + span / (1.0 + torch.exp(-14.427 * (u - 0.5)))
        out_b = torch.where(edge_amt > 1e-4, out_b + edge_amt * (snapped - out_b), out_b)
        out[r0:r1] = out_b
    return out


def _adaptive_blur(d: torch.Tensor, edge_map: torch.Tensor,
                   sigma: float = 2.0, kernel_size: int = 5) -> torch.Tensor:
    """Gaussian smoothing that weakens near hard depth boundaries.

    Interior stays fully smoothed (the comb-tooth fix); strong edges keep most
    of their original depth so silhouettes stay crisp instead of being smeared
    into a widened transition band. A partial smoothing is kept at the edge so
    single-texel steps still shed teeth.
    """
    protection = edge_map * 0.6
    smooth = _gaussian_blur(d, sigma=sigma, kernel_size=kernel_size)
    return smooth * (1.0 - protection) + d * protection


def _edge_fade(w: int, device) -> torch.Tensor:
    """Parallax -> 0 over the outer 1.2% of the width (border monotonicity)."""
    x = torch.arange(w, device=device, dtype=torch.float32) / max(w - 1, 1)
    return _smoothstep(torch.minimum(x, 1.0 - x), 0.0, 0.012)


def _scan_eye(off_src: torch.Tensor, d_src: torch.Tensor, t: torch.Tensor,
              reach: int, w: int, u: torch.Tensor) -> torch.Tensor:
    """Occlusion-aware crossing scan for one block of rows; returns the float
    source-x column index per (block-row, column)."""
    t_view = t.view(1, 1, -1)
    e = t_view + off_src
    e0, e1 = e[..., :-1], e[..., 1:]
    den = (e1 - e0)
    cross = (e0 * e1 <= 0.0) & (den.abs() > 1e-5)            # (hb, W, T-1)
    f = (-e0 / den).clamp(0.0, 1.0)
    t_idx = torch.arange(2 * reach, device=off_src.device, dtype=torch.float32)
    root_t = (t_idx.view(1, 1, -1) + f) - reach               # (hb, W, T-1)
    d_root = d_src[..., :-1] + f * (d_src[..., 1:] - d_src[..., :-1])
    score = torch.where(cross, d_root, torch.full_like(d_root, -1e9))
    best = score.argmax(-1)                                   # (hb, W)
    best_t = torch.gather(root_t, 2, best.unsqueeze(-1)).squeeze(-1)
    has = score.max(-1).values > -1e8
    best_t = torch.where(has, best_t, torch.zeros_like(best_t))
    picked_d = torch.gather(d_root, 2, best.unsqueeze(-1)).squeeze(-1)
    return (u.view(1, -1).float() + best_t).clamp(0, w - 1), has, picked_d


def _edge_suppress(d: torch.Tensor, width: int = 13) -> torch.Tensor:
    """Smooth 0..1 ramp that is high along hard depth boundaries and ~0 in
    flat interiors. Applied to the parallax shift so the inverse gather never
    crosses a silhouette. Flat-interior parallax is kept; the edge band turns
    rigid (protective zone), which both keeps the silhouette crisp and stops
    bright background bleeding into the near region.

    Edge strength = |dx| + |dy| gradient of the depth map, normalized against
    its robust 90th percentile, then widened with a small Gaussian so the band
    has a soft shoulder instead of a 1-px staircase, wide enough to cover the disocclusion strip exposed next to the silhouette.
    """
    gx = (d[:, 1:] - d[:, :-1]).abs()
    gy = (d[1:, :] - d[:-1, :]).abs()
    g = torch.zeros_like(d)
    g[:, :-1] += gx
    g[:, 1:] += gx
    g[:-1, :] += gy
    g[1:, :] += gy
    nz = g[g > 1e-4]
    if nz.numel() < 100:
        return torch.zeros_like(d)
    p90 = torch.quantile(nz, 0.90)
    w = _smoothstep(g / max(p90, 1e-6), 0.35, 0.85)
    return _gaussian_blur(w, sigma=4.0, kernel_size=width)


def _warp_eyes(image: torch.Tensor, d: torch.Tensor, strength: float,
               conv: float, edgeW: torch.Tensor, chunk_rows: int | None = None,
               edge_map: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Occlusion-aware inverse gather for both eyes, sharing the row-wise gathers.

    For each output column u, solve  e(t) = t + K*(d(u+t) - conv) = 0  over the
    disparity span and keep the crossing with the NEAREST (largest) depth — that
    is what occlusion means. Ported from the reference app's offset-search +
    Newton refine, done in one vectorised scan (still image, no temporal).

    edge_map (a 0..1 ramp, high along hard depth boundaries) is only an
    auxiliary stabiliser: it shrinks the shift near silhouettes so the crossing
    scan has less work to do.

    Returns (left, right, masks) with masks = {"left_valid", "left_depth",
    "right_valid", "right_depth"} — valid is True where a crossing was found,
    depth is the picked source depth (nearer = 1). Pixels with no crossing are
    the exposure band exposed behind the silhouette.
    """
    h, w = d.shape
    device = d.device
    if chunk_rows is None:
        chunk_rows = _chunk_rows(h, w)
    if edge_map is None:
        edge_map = _edge_suppress(d)
    # Signed left-eye offset (eye_sign=-1); the right eye is its exact negation.
    # Fraction is taken of the shorter dimension so landscape images do not
    # get disproportionately larger physical shifts.
    span = min(h, w)
    a = 0.5 * strength * span * (d - conv) * edgeW.view(1, w)   # (H, W)
    a = a * (1.0 - 0.95 * edge_map)
    reach = int(a.abs().max().item()) + 2
    T = 2 * reach + 1

    u = torch.arange(w, device=device)
    ti = torch.arange(-reach, reach + 1, device=device)      # long (indexing)
    t = ti.float()                                           # float (e math)
    # integer source columns for the scan: (W, T)
    xs = (u.view(-1, 1) + ti.view(1, -1)).clamp(0, w - 1)    # (W, T)
    a_flat = a.reshape(-1)
    d_flat = d.reshape(-1)

    x_final_l = torch.empty(h, w, device=device)
    x_final_r = torch.empty(h, w, device=device)
    valid_l = torch.zeros(h, w, device=device, dtype=torch.bool)
    valid_r = torch.zeros(h, w, device=device, dtype=torch.bool)
    depth_l = torch.zeros(h, w, device=device)
    depth_r = torch.zeros(h, w, device=device)
    rows = torch.arange(h, device=device)

    for r0 in range(0, h, chunk_rows):
        r1 = min(r0 + chunk_rows, h)
        hb = r1 - r0
        gi = rows[r0:r1].view(hb, 1, 1) * w + xs.view(1, w, T)  # (hb, W, T)
        off_src = a_flat[gi]                                  # (hb, W, T)
        d_src = d_flat[gi]                                    # (hb, W, T)

        x_final_l[r0:r1], valid_l[r0:r1], depth_l[r0:r1] = _scan_eye(off_src, d_src, t, reach, w, u)
        x_final_r[r0:r1], valid_r[r0:r1], depth_r[r0:r1] = _scan_eye(-off_src, d_src, t, reach, w, u)

    gy = (torch.arange(h, device=device, dtype=torch.float32).view(-1, 1).expand(h, w)
          * 2.0 / max(h - 1, 1)) - 1.0

    outs = []
    for x_final in (x_final_l, x_final_r):
        gx = (x_final * 2.0 / max(w - 1, 1)) - 1.0
        grid = torch.stack([gx, gy], -1).unsqueeze(0)        # (1, H, W, 2)
        out = F.grid_sample(image.unsqueeze(0).float(), grid, mode="bilinear",
                            padding_mode="border", align_corners=True)[0]
        outs.append(out.clamp_(0.0, 1.0))
    masks = {"left_valid": valid_l, "left_depth": depth_l,
             "right_valid": valid_r, "right_depth": depth_r}
    return outs[0], outs[1], masks


def synthesize_stereo(
    image: torch.Tensor,
    depth: torch.Tensor,
    strength: float = 0.006,
    convergence: float | None = None,
    max_depth_m: float | None = None,
    fg: torch.Tensor | None = None,
    subject_enhance="low",
    depth_curve="log",
    normal: torch.Tensor | None = None,
    depth_processing: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Warp one view into rectified left/right images from metric depth.

    Normalized-disparity model:
      - depth -> robust percentile [0,1] (1=near, 0=far)
      - overall range stretch (nearer regions get larger slope, whole image)
      - subject-local stretch (interior gradient spreads over [lo, 1.0],
        plus a gain curve amplifying mid-range slope)
      - frontal-portrait elliptical bump (face/chest relief, skipped for
        landscape subjects)
      (the two subject-enhancement steps, skipped when subject_enhance is off)
      - asymmetric RGB-guided bilateral refine (background-only smoothing; with
        an explicit foreground mask, foreground borrows only from foreground)
      - edge-adaptive Gaussian (interior full smooth, silhouettes keep their
        depth so the contour stays crisp)
      - range expansion around the screen plane (auto: subject median;
        explicit value kept): the mid-distance is protected at slope 1 while
        far distances recede harder, then the scene recedes by DEPTH_PUSH_BACK
      - per-pixel shift = eye * 0.5 * strength * (d - convergence), solved
        occlusion-aware (nearest-depth crossing wins)

    Args:
        image: (3, H, W) float in [0, 1].
        depth: (H, W) metric depth, meters. inf/NaN (sky) clamped to max_depth_m.
        strength: max total disparity as a fraction of the shorter image
            dimension. 0.004 weak / 0.006 mid / 0.009 strong (reference presets).
        convergence: depth (0=far, 1=near) that sits exactly on the screen
            plane; nearer pops out, farther recedes. None = auto (median of the
            final normalized depth over the foreground region).
        max_depth_m: clamp for sky/void depth. None = auto (99th percentile of
            finite depth, clamped to 5-500m).
        fg: optional foreground mask (H, W), bool/float; the subject region
            for subject stretch, frontal bump, bilateral foreground protection
            and the auto screen-plane estimation. None = whole image.
        subject_enhance: "low" / "medium" / "high" / "off" (legacy boolean True
            maps to "low", False to "off"). "off" skips both steps.
        depth_curve: "log" (default, -log z, more even near/far balance) / "inverse" (1/z,
            closest to real parallax) / "linear" (raw metric depth). Applied at the percentile-normalization step.
        normal: (H, W, 3) unit normal from MoGe (optional, ignored by other backends) — when provided,
            its energy is fused into the warp edge suppression to sharpen silhouette transitions.
        depth_processing: when False, skips the stretch/normalize/enhance/bilateral/blur preparation
            (keeps only the percentile normalization). The normal fusion at the warp stage always applies.

    Returns (left, right, meta) where meta carries the convergence,
    max_depth_m, per-eye valid masks and the left/right consistency stats.
    """
    if max_depth_m is None:
        max_depth_m = auto_max_depth_m(depth)

    device = image.device

    z = depth.to(device, dtype=torch.float32)
    z = torch.where(torch.isfinite(z), z, torch.full_like(z, max_depth_m))
    z = z.clamp(min=MIN_DEPTH_M, max=max_depth_m)

    if depth_processing:
        d, edge_map = prepare_depth(z, image, fg, subject_enhance, depth_curve)
    else:
        # 绕过拉伸/归一化/增强/平滑/bilateral 整个步骤，只保留 percentile 归一化。
        d = _percentile_depth(z, depth_curve)
        edge_map = _edge_suppress(d)
    edge_map = apply_normal_edge(edge_map, normal)

    # Screen plane comes from the depth actually used for the warp (post
    # enhancement and smoothing), not from the raw percentile depth. The
    # range is then expanded around the screen plane: the mid-distance (the
    # band around the plane) is protected, while far distances recede harder.
    if convergence is None:
        convergence = _subject_median(d, fg)
    x = d - convergence                                 # positive = near side
    near = torch.clamp(x, min=0.0)                      # pop-out side
    mid = torch.clamp(x, max=0.0)                       # protected mid-distance (slope 1)
    far_over = torch.clamp(-x - DEPTH_EXPAND_BAND, min=0.0)
    t = (far_over / DEPTH_EXPAND_BLEND).clamp(0.0, 1.0)
    far_extra = far_over * (DEPTH_EXPAND_FAR - 1.0) * t
    meta_final_depth = convergence + near * DEPTH_EXPAND_NEAR + mid - far_extra
    # Re-center the expanded range so the subject sits on the screen plane:
    # range expansion can push global stats far below the plane (e.g. heavy
    # far background), which would bias every warp shift in one direction.
    subj_mask = fg.bool() if fg is not None else (d > 0.5)
    if subj_mask.sum().item() >= 100:
        _center_bias = float(meta_final_depth[subj_mask].mean()) - convergence
    else:
        _center_bias = float(meta_final_depth.mean()) - convergence
    meta_final_depth = meta_final_depth - _center_bias
    d = meta_final_depth - DEPTH_PUSH_BACK
    edgeW = _edge_fade(image.shape[-1], device)

    left, right, masks = _warp_eyes(image, d, strength, convergence, edgeW, edge_map=edge_map)
    # Left/right consistency: where both eyes found a crossing, compare the
    # two picked source depths. Pixels where only one eye found one are the
    # silhouette-sliver exposure band and are counted as gaps, not mismatch.
    both_valid = masks["left_valid"] & masks["right_valid"]
    depth_diff = (masks["left_depth"] - masks["right_depth"]).abs()
    if both_valid.sum() > 0:
        consistency_mean = float(depth_diff[both_valid].mean())
        consistency_bad_pct = float((depth_diff[both_valid] > 0.3).float().mean() * 100.0)
    else:
        consistency_mean = 0.0
        consistency_bad_pct = 100.0
    hole = (~masks["left_valid"]) | (~masks["right_valid"])
    meta = {
        "convergence": convergence,
        "max_depth_m": max_depth_m,
        "depth_curve": depth_curve,
        "left_valid": masks["left_valid"],
        "left_depth": masks["left_depth"],
        "right_valid": masks["right_valid"],
        "right_depth": masks["right_depth"],
        "disocclusion": hole,
        "final_depth": meta_final_depth,
        "consistency": {
            "mean": consistency_mean,
            "bad_pct": consistency_bad_pct,
            "hole_pct": float(hole.float().mean() * 100.0),
        },
    }
    return left, right, meta
