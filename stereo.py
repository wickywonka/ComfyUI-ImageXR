from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    from .depth_refine import apply_normal_edge, relief_from_normal, relief_from_depth
except ImportError:
    # 直接 import stereo 时（无父包），使用顶层模块。
    from depth_refine import apply_normal_edge, relief_from_normal, relief_from_depth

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
# 近距离 pop-out 斜率：d > conv 时实际斜率为该值。合并了原整体拉伸的近端增益。
DEPTH_EXPAND_NEAR = 3.0
# 远距离扩充因子：超出保护带后的斜率。1.0 = 不放大（基准斜率 1），
# >1 拉远、<1 压缩。远端物体（如远墙书架）的局部层次按该斜率保留。
DEPTH_EXPAND_FAR = 0.8

# 边缘带视差抑制上限：edge_map=1 处仍保留 (1-该值) 的视差。
# 过低会钉住剪影、损失主体轮廓立体感；过高会放宽背景渗入。隐藏常量。
EDGE_SUPPRESS_MAX = 0.7

# 深度硬边上的映射正向跳变是遮挡显露区；边缘带达到该强度才允许判定为空缺。
DISOCCLUSION_EDGE_MIN = 0.2

# 左右眼选中深度差超过该值（归一化单位）计为不一致。隐藏常量。
CONSISTENCY_BAD_THRESHOLD = 0.3

# 远端视差安全上限（归一化单位）：warp 前对 (d-conv) 负分支做弱 tanh 压缩。
# 取值大于正常远端范围，正常远端近似线性（保留书架等远端层次），
# 只对极远端渐进饱和；正分支（近端 pop-out）不受影响。隐藏常量。
FAR_DISPARITY_LIMIT = 2.0

# 法线起伏重建：注入到归一化深度的高频起伏幅度（占主体深度范围的比例）。
# 仅 MoGe 法线 + 主体 mask 同时存在时生效。隐藏常量。
NORMAL_RELIEF_GAIN = 0.08
# 起伏符号：MoGe 法线轴向约定若使凸起变凹陷，翻转为 -1。
NORMAL_RELIEF_SIGN = 1.0

# 深度高通起伏注入幅度（主体带单位）：叠加到全局连续基底上，恢复部件级立体。
# 仅主体 mask 存在时生效，羽化 mask 保证边界连续。隐藏常量。
DEPTH_RELIEF_GAIN = 0.6

# 视角档位注入的竖直视差系数：view_mode 的角度档位按该系数叠加轻量竖直偏移，
# 让平视以外的拍摄方式获得少量竖向分离感，不引入真实相机标定。
VIEW_MODE_GAIN = 0.25

# 7档视角：角度档位（角度 /30 归一化系数），flat（默认平视）为中心档。
VIEW_MODE_DEGREES = (-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0)


def _view_mode_degrees(view_mode):
    """Normalize view_mode to a degree value (0.0 = flat/level)."""
    if view_mode == "flat" or view_mode is None:
        return 0.0
    deg = float(view_mode)
    if deg not in VIEW_MODE_DEGREES:
        raise ValueError(
            f"view_mode must be flat or one of {sorted(VIEW_MODE_DEGREES)}, got {view_mode!r}"
        )
    return deg




def _smoothstep(x: torch.Tensor, e0: float, e1: float) -> torch.Tensor:
    t = ((x - e0) / max(e1 - e0, 1e-8)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# torch.quantile caps its input near 2^24 elements; subsample above 8M.
_QUANTILE_MAX = 1 << 23


def _safe_quantile(t: torch.Tensor, q) -> torch.Tensor:
    """Quantile over a flattened tensor, subsampling deterministically when the
    element count exceeds torch.quantile's ~16.7M limit. Percentiles are robust
    statistics; a fixed-stride sample keeps results reproducible for caching."""
    flat = t.reshape(-1)
    n = flat.numel()
    if n > _QUANTILE_MAX:
        step = (n + _QUANTILE_MAX - 1) // _QUANTILE_MAX
        flat = flat[::step]
    if torch.is_tensor(q):
        q = q.to(flat.device)
    return torch.quantile(flat, q)


def _percentile_depth(z: torch.Tensor, fg: torch.Tensor | None = None) -> torch.Tensor:
    """Normalize metric depth to [0,1], 1=near 0=far, robust to sky.

    1%-98% percentile stretch over the whole image: flat scenes collapse to
    ~0.5 (no parallax), outliers/sky don't compress the subject. The map is
    continuous across the silhouette (no mask boundary), so it never creates a
    jagged contour or an amplified disocclusion halo. Subject relief is added
    separately as a feathered high-pass (relief_from_depth), not by re-banding.

    When `fg` marks >=100 foreground pixels, the stretch band [1%, 98%] is taken
    from the foreground region only, keeping the foreground's subject contrast
    while background keeps its raw gradient (clip still applies).
    """
    src = -torch.log(z)
    q = torch.tensor([0.01, 0.98], device=z.device)
    if fg is not None:
        fg_mask = fg.bool()
        if int(fg_mask.sum().item()) >= 100:
            lo_fg, hi_fg = _safe_quantile(src[fg_mask], q)
            if hi_fg - lo_fg >= 1e-4:
                return ((src - lo_fg) / (hi_fg - lo_fg)).clamp_(0.0, 1.0)
    lo, hi = _safe_quantile(src, q)
    if hi - lo < 1e-4:
        return torch.full_like(z, 0.5)
    d = (src - lo) / (hi - lo)        # larger src = nearer
    return d.clamp_(0.0, 1.0)


def auto_max_depth_m(depth: torch.Tensor) -> float:
    """Far reference (sky/void clamp) derived from the depth's own far tail."""
    finite = depth[torch.isfinite(depth)]
    if finite.numel() < 100:
        return 60.0
    far = float(_safe_quantile(finite, 0.99))
    return min(max(far, 1.0), 500.0)


def _subject_median(d: torch.Tensor, fg: torch.Tensor | None = None) -> float:
    """Screen-plane depth (0=far, 1=near) for an already-normalized depth map:
    the median depth over the foreground region (explicit foreground mask when
    given, else d > 0.5). Falls back to the overall 20th percentile when no
    foreground is detected."""
    subj = fg.bool() if fg is not None else (d > 0.5)
    if subj.sum().item() < 100:
        return float(_safe_quantile(d, 0.20))
    # Clamp to a sane ceiling: on saturated scenes the enhanced subject depth
    # stacks at the top of the range (median -> 1.0), which would flatten the
    # whole subject to a single plane at the max. The screen plane must stay
    # inside the subject's sane depth band.
    return min(float(_safe_quantile(d[subj], 0.50)), 0.95)


def auto_convergence(depth: torch.Tensor, max_depth_m: float, fg: torch.Tensor | None = None) -> float:
    """Screen-plane depth (0=far, 1=near) derived from raw metric depth: the
    median normalized depth of the foreground region. Kept for callers/tests
    that need a convergence value from the un-enhanced depth; the synthesis
    pipeline computes convergence on the final, post-enhancement depth."""
    z = torch.where(torch.isfinite(depth), depth, torch.full_like(depth, max_depth_m))
    z = z.clamp(min=MIN_DEPTH_M, max=max_depth_m)
    d = _percentile_depth(z, fg)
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


def _scan_eye(off_src: torch.Tensor, d_src: torch.Tensor, edge_src: torch.Tensor,
              t: torch.Tensor, reach: int, w: int, u: torch.Tensor,
              fill_gaps: bool = True,
              ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Occlusion-aware crossing scan with per-eye disocclusion background fill.

    A positive jump across a hard depth edge is a gap in the forward warp, not
    a visible surface. Exclude those artificial crossings and reflect a strip
    from the farther side into the gap. Valid remains False there so the output
    masks still describe the filled disocclusion, not the reflected source.

    When `fill_gaps` is False (edit-model mode) the reflected-strip fill is
    skipped; the rendered images keep unreliable pixels empty (black), with
    valid=False keeping the masks flagging what the edit model must inpaint.
    """
    t_view = t.view(1, 1, -1)
    e = t_view + off_src
    e0, e1 = e[..., :-1], e[..., 1:]
    den = e1 - e0
    cross = (e0 * e1 <= 0.0) & (den.abs() > 1e-5)            # (hb, W, T-1)
    f = (-e0 / den).clamp(0.0, 1.0)
    t_idx = torch.arange(2 * reach, device=off_src.device, dtype=torch.float32)
    root_t = (t_idx.view(1, 1, -1) + f) - reach               # (hb, W, T-1)
    d0, d1 = d_src[..., :-1], d_src[..., 1:]
    d_root = d0 + f * (d1 - d0)
    edge_pair = torch.maximum(edge_src[..., :-1], edge_src[..., 1:])
    gap = (cross & (e0 < 0.0) & (e1 > 0.0) & (den > 1.0)
           & (edge_pair > DISOCCLUSION_EDGE_MIN))

    score = torch.where(cross & ~gap, d_root, torch.full_like(d_root, -1e9))
    best = score.argmax(-1)                                   # (hb, W)
    best_t = torch.gather(root_t, 2, best.unsqueeze(-1)).squeeze(-1)
    has = score.max(-1).values > -1e8
    picked_d = torch.gather(d_root, 2, best.unsqueeze(-1)).squeeze(-1)
    picked_d = torch.where(has, picked_d, torch.zeros_like(picked_d))
    best_t = torch.where(has, best_t, torch.zeros_like(best_t))
    x_final = u.view(1, -1).float() + best_t

    if fill_gaps:
        # A gap has no valid source. Reflect the adjacent far-background strip:
        # left gaps extend left from the far endpoint, right gaps extend right.
        gap_score = torch.where(gap, d_root, torch.full_like(d_root, -1e9))
        gap_best = gap_score.argmax(-1)
        has_gap = gap_score.max(-1).values > -1e8
        gi = gap_best.unsqueeze(-1)
        gap_e0 = torch.gather(e0, 2, gi).squeeze(-1)
        gap_e1 = torch.gather(e1, 2, gi).squeeze(-1)
        gap_d0 = torch.gather(d0, 2, gi).squeeze(-1)
        gap_d1 = torch.gather(d1, 2, gi).squeeze(-1)
        left_x = u.view(1, -1).float() + gap_best.float() - reach
        fill_left = left_x + gap_e0
        fill_right = left_x + 1.0 + gap_e1
        fill_x = torch.where(gap_d0 < gap_d1, fill_left, fill_right)
        x_final = torch.where(has, x_final,
                              torch.where(has_gap, fill_x, u.view(1, -1).float()))
    else:
        # Edit-model mode: no reflected fill; identity fallback is kept and the
        # valid/masks describe what the edit model must inpaint.
        x_final = torch.where(has, x_final, u.view(1, -1).float())
    return x_final, has, picked_d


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
    p90 = _safe_quantile(nz, 0.90)
    w = _smoothstep(g / max(p90, 1e-6), 0.35, 0.85)
    return _gaussian_blur(w, sigma=4.0, kernel_size=width)



def _warp_eyes(image: torch.Tensor, d: torch.Tensor, z: torch.Tensor,
               conv_z: float, strength: float, edgeW: torch.Tensor,
               chunk_rows: int | None = None,
               edge_map: torch.Tensor | None = None,
               adaptive_reach: bool = False,
               focal_px: float | None = None,
               ipd_mm: float = 40.0,
               auto_strength: bool = True,
               view_mode: str = "flat",
               fill_gaps: bool = True) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Occlusion-aware inverse gather for both eyes, sharing the row-wise gathers.

    For each output column u, solve  e(t) = t + K*(z(u+t) - conv_z) = 0  over the
    disparity span and keep the crossing with the NEAREST (largest) depth — that
    is what occlusion means. Ported from the reference app's offset-search +
    Newton refine, done in one vectorised scan (still image, no temporal).

    The shift is the strict geometric rectilinear warp ∝ (1/z - 1/conv_z):
    the clamped metric depth z and the metric screen-plane reference conv_z give
    the signed displacement. The mapped depth d is used for the
    occlusion scan/preview/meta ordering. Fraction is taken of the shorter
    dimension so landscape images do not get disproportionately larger
    physical shifts.

    edge_map (a 0..1 ramp, high along hard depth boundaries) stabilises the
    shift near silhouettes and identifies hard-edge forward-warp gaps that
    need per-eye background fill.

    Returns (left, right, masks) with masks = {"left_valid", "left_depth",
    "right_valid", "right_depth", "left_disp", "right_disp"} — valid is True
    where a crossing was found, depth is the picked source depth (nearer = 1),
    and the per-eye disp maps carry the absolute rectilinear displacement
    (px) that the warp applied per output column per eye. Hard-edge
    forward-warp gaps are marked invalid and filled independently in each eye
    by reflecting the adjacent farther-background strip; they remain false in
    the valid masks.

    When auto_strength is on (default) and focal_px is known (Depth Pro 2 /
    MoGe), the strict shift scale is the physical rectilinear scale f_px *
    (ipd_mm/1000) (px per 1/m): the strength slider is bypassed. With
    auto_strength off, the flat stylized 0.5*strength*span scale is used and
    the focal / ipd_mm are ignored. Without a focal (DA3 / PXDepth), the flat
    stylized scale is kept.

    view_mode is a light vertical-parallax overlay for pitched framings:
    "flat" (default) keeps the strict rectilinear warp unchanged; angle
    levels (e.g. "-30"/"-20"/"-10"/"10"/"20"/"30") overlay a small degree-scaled
    vertical shift (negative degrees = camera looking down, positive = up)
    along the depth gradient, each by a small fraction of the horizontal shift.

    fill_gaps: when False (edit-model mode) the reflected-strip gap fill is
    skipped and the rendered outputs stay empty (black) in the unreliable
    pixels, flagged by the per-eye masks. Default True keeps the rendered
    content filled either by strict crossing or reflected gap fill.
    """
    view_deg = _view_mode_degrees(view_mode)
    h, w = d.shape
    device = d.device
    if chunk_rows is None:
        chunk_rows = _chunk_rows(h, w)
    if edge_map is None:
        edge_map = _edge_suppress(d)
    # Signed left-eye offset (eye_sign=-1); the right eye is its exact negation.
    span = min(h, w)
    # Strict geometric stereo: shift ∝ (1/z - 1/conv_z), the rectilinear stereo
    # warp. z is the clamped raw metric depth, conv_z the screen-plane reference.
    # Callers floor z with a relative eps so 1/z is finite without a flat bump.
    conv_abs = max(float(conv_z), 1e-6)
    # Absolute relative eps floor to avoid inf for zero-depth.
    eps = max(float(z.max().item()) * 1e-3, 1e-6)
    raw_a = 1.0 / (z + eps) - 1.0 / (conv_abs + eps)
    if auto_strength and focal_px and focal_px > 0:
        physical = focal_px * (ipd_mm / 1000.0)           # px per (1/m)
        a = physical * raw_a * edgeW.view(1, w)           # auto: pure physical scale
    else:
        a = 0.5 * strength * span * raw_a * edgeW.view(1, w)
    a = a * (1.0 - EDGE_SUPPRESS_MAX * edge_map)

    u = torch.arange(w, device=device)
    a_flat = a.reshape(-1)
    d_flat = d.reshape(-1)
    edge_flat = edge_map.reshape(-1)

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
        # Per-block scan width: a crossing satisfies |t| <= max|a| in the block,
        # so the block's own max offset covers every crossing. Same result as a
        # global reach (up to ~1e-6 float rounding), without paying the worst
        # row's width everywhere.
        if adaptive_reach:
            # Follow the block's propagation spread: the worst offsets plus the
            # local residual spread give a coverage-safe reach that varies per
            # block instead of a blind max+2.
            chunk_a = a[r0:r1]
            reach = int(chunk_a.abs().max().item() + chunk_a.std().item() + 2)
        else:
            reach = int(a[r0:r1].abs().max().item()) + 2
        T = 2 * reach + 1
        # The monolithic (hb, W, T) gathers below scale with hb*w*T, so sub-
        # chunk large blocks to keep the per-block transient peak bounded.
        # Each row is still visited exactly once, so results are unchanged.
        eff_rows = max(1, min(hb, (1 << 22) // max(w * T, 1)))
        for s0 in range(r0, r1, eff_rows):
            s1 = min(s0 + eff_rows, r1)
            shb = s1 - s0
            ti = torch.arange(-reach, reach + 1, device=device)   # long (indexing)
            t = ti.float()                                        # float (e math)
            xs = (u.view(-1, 1) + ti.view(1, -1)).clamp(0, w - 1)  # (W, T)
            gi = rows[s0:s1].view(shb, 1, 1) * w + xs.view(1, w, T)  # (shb, W, T)
            off_src = a_flat[gi]                                  # (shb, W, T)
            d_src = d_flat[gi]                                    # (shb, W, T)
            edge_src = edge_flat[gi]                              # (shb, W, T)

            x_final_l[s0:s1], valid_l[s0:s1], depth_l[s0:s1] = _scan_eye(
                off_src, d_src, edge_src, t, reach, w, u, fill_gaps=fill_gaps)
            x_final_r[s0:s1], valid_r[s0:s1], depth_r[s0:s1] = _scan_eye(
                -off_src, d_src, edge_src, t, reach, w, u, fill_gaps=fill_gaps)

    gy = (torch.arange(h, device=device, dtype=torch.float32).view(-1, 1).expand(h, w)
          * 2.0 / max(h - 1, 1)) - 1.0
    if view_deg != 0.0:
        # Light vertical parallax overlay: shift the sampling plane by a small
        # depth-dependent amount (negative angle = camera looking down -> +y,
        # positive angle = camera tilted up -> -y) so pitched framings get a
        # hint of vertical parallax without a physical camera pose.
        v_sign = 1.0 if view_deg < 0.0 else -1.0
        gy = gy + (2.0 * (v_sign * VIEW_MODE_GAIN
                          * (abs(view_deg) / 30.0) * a) / max(h - 1, 1))

    outs = []
    for x_final, valid in ((x_final_l, valid_l), (x_final_r, valid_r)):
        gx = (x_final * 2.0 / max(w - 1, 1)) - 1.0
        grid = torch.stack([gx, gy], -1).unsqueeze(0)        # (1, H, W, 2)
        out = F.grid_sample(image.unsqueeze(0).float(), grid, mode="bilinear",
                            padding_mode="border", align_corners=True)[0]
        if not fill_gaps:
            # Edit mode: no reflected fill and no identity content either —
            # mark unreliable pixels with a green fill for the edit model
            # to repair, flagged by the per-eye masks.
            missing = (~valid).unsqueeze(0)                  # (1, H, W)
            green = torch.zeros_like(out)
            green[1] = 1.0                                   # green channel
            out = torch.where(missing, green, out)
        outs.append(out.clamp_(0.0, 1.0))
    # Per-eye effective rectilinear displacement (px) actually applied per output
    # column — hot = strong pop/pull, cool = flat.
    u_view = u.view(1, w).float()
    left_disp = (x_final_l - u_view).abs()
    right_disp = (x_final_r - u_view).abs()
    masks = {"left_valid": valid_l, "left_depth": depth_l,
             "right_valid": valid_r, "right_depth": depth_r,
             "left_disp": left_disp, "right_disp": right_disp}
    return outs[0], outs[1], masks


def _gate_residual(d: torch.Tensor, edge_map: torch.Tensor) -> torch.Tensor:
    """Blend the hard-edged warp depth with a smoothed repair for soft regions.

    Strong edges (edge_map ~ 1) keep the original depth; soft/smooth regions
    (edge_map ~ 0) borrow the gaussian-smoothed depth so soft boundaries pick up
    a small residual rather than staying noisy. Convex mix, same shape/dtype.
    """
    gate = edge_map.clamp(0.0, 1.0)
    smooth = _gaussian_blur(d, sigma=2.0, kernel_size=5)
    return gate * d + (1.0 - gate) * smooth


def _compress_far_disparity(d: torch.Tensor, convergence: float) -> torch.Tensor:
    """Gentle safety cap on the far (behind-screen) branch of d-convergence.
    The tanh knee sits far beyond the normal far range, so ordinary far depth
    stays near-linear and keeps local structure (e.g. a bookshelf on a far
    wall); only extreme far is lightly saturated. The near pop-out branch is
    untouched."""
    delta = d - convergence
    return convergence + torch.where(
        delta >= 0, delta,
        -FAR_DISPARITY_LIMIT * torch.tanh(-delta / FAR_DISPARITY_LIMIT),
    )


def synthesize_stereo(
    image: torch.Tensor,
    depth: torch.Tensor,
    strength: float = 0.006,
    convergence: float | None = None,
    max_depth_m: float | None = None,
    fg: torch.Tensor | None = None,
    normal: torch.Tensor | None = None,
    depth_processing: bool = True,
    range_expand: bool = True,
    gate_refine: bool = False,
    adaptive_reach: bool = False,
    depth_mapping: str = "raw",
    focal_px: float | None = None,
    ipd_mm: float = 40.0,
    auto_strength: bool = True,
    view_mode: str = "flat",
    fill_gaps: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Warp one view into rectified left/right images from metric depth.

    Geometric-disparity model:
      - clamped metric depth (inf/NaN clamped to max_depth_m) mapped with the
        chosen depth_mapping (raw/log/sqrt/normalized) for the processed depth;
        subject relief added as a feathered high-pass
      - asymmetric RGB-guided bilateral refine (background-only smoothing; with
        an explicit foreground mask, foreground borrows only from foreground)
      - edge-adaptive Gaussian (interior full smooth, silhouettes keep their
        depth so the contour stays crisp)
      - range expansion around the screen plane (auto: subject median;
        explicit value kept): near distances pop out harder, the mid-distance
        is protected at slope 1 while far distances recede harder, then the
        scene recedes by DEPTH_PUSH_BACK
      - per-pixel shift = eye * scale * (1/z - 1/conv_z), solved
        occlusion-aware (nearest-depth crossing wins); scale is the physical
        f_px * (ipd_mm/1000) when a focal is available, else 0.5 * strength * span

    Args:
        image: (3, H, W) float in [0, 1].
        depth: (H, W) metric depth, meters. inf/NaN (sky) clamped to max_depth_m.
        strength: max total disparity as a fraction of the shorter image
            dimension. 0.004 weak / 0.006 mid / 0.009 strong (reference presets).
        convergence: metric depth (meters) that sits exactly on the screen
            plane; nearer pops out, farther recedes. None = auto (median of the
            clamped metric depth over the foreground region).
        max_depth_m: clamp for sky/void depth. None = auto (99th percentile of
            finite depth, clamped to 5-500m).
        fg: optional foreground mask (H, W), bool/float; the subject region
            for bilateral foreground protection and the auto screen-plane estimation.
            None = whole image.
        normal: (H, W, 3) unit normal from MoGe (optional, ignored by other backends) — when provided,
            its direction discontinuity is fused into the warp edge suppression to sharpen silhouette transitions.
        depth_processing: when False, skips the RGB-guided bilateral /
            edge-adaptive-blur preparation chain (relief/normal fusion still
            applies). The normal fusion at the warp stage always applies.
        range_expand: when False, skips the range-expansion + center-bias / push-back preparation
            (the warp gets the mapped processed depth directly).
        gate_refine: when True, blends a gate-residual repair for soft boundary
            regions after the preparation chain (optional, default off).
        adaptive_reach: when True, derives the per-block warp reach from the
            block's propagation spread instead of the flat max+2 (optional).
        depth_mapping: selects the raw direction mapping used for the processed
            depth that feeds the occlusion scan / preview / meta:
              - "raw"     (default): -z, pure direction flip
              - "log"               : -log(z), legacy log compression
              - "sqrt"              : -sqrt(z), soft sublinear compression
              - "normalized"        : -z / max(z), linear scaling by max depth
            The geometric warp always consumes the clamped raw metric depth
            via a strict 1/z shift (the mapping does not affect it).
        focal_px: estimated focal length in input pixels (Depth Pro 2 / MoGe).
            When provided, the strict shift is the physical f_px * (ipd_mm/1000)
            rectilinear scale, modulated by the strength knob (default 0.009 =
            neutral). Unspecified -> flat stylized 0.5*strength*span scale.
        ipd_mm: effective interpupillary distance in mm (default 40 mm), used as
            the baseline in the physical scale when focal_px is known.
        auto_strength: when True (default) and focal_px is known, the strict
            warp uses the physical scale (ipd_mm baseline) directly and bypasses
            the strength knob; when False, only the flat stylized strength is
            used and the focal / ipd_mm are ignored. Without a focal, flat
            stylized behavior applies either way.
        view_mode: optional "flat" (default) / angle levels ("-30"/"-20"/"-10"/
            "10"/"20"/"30") preset. Angle levels add a light depth-dependent
            vertical parallax offset (a hint of pitch) on top of the strict
            rectilinear warp.
        fill_gaps: when False (edit-model mode), the reflected-strip gap fill is
            skipped and the masks describe exactly which pixels the edit model
            must inpaint.

    Returns (left, right, meta) where meta carries the convergence (the metric
    screen-plane reference in meters), max_depth_m, per-eye valid masks, the
    per-eye effective displacement maps (left_disp/right_disp, px) and the
    left/right consistency stats.
    """
    if max_depth_m is None:
        max_depth_m = auto_max_depth_m(depth)

    device = image.device

    z = depth.to(device, dtype=torch.float32)
    z = torch.where(torch.isfinite(z), z, torch.full_like(z, max_depth_m))
    z = z.clamp(max=max_depth_m)
    # Relative floor keeps log/sqrt/1/z finite without flattening tiny depths.
    max_z = float(z.max().item()) if float(z.max().item()) > 0.0 else 1.0
    eps = max(max_z * 1e-4, 1e-6)
    z = torch.clamp(z + eps, min=eps)

    if depth_mapping == "log":
        # Legacy log compression (kept for backwards compatibility).
        d = -torch.log(z)
    elif depth_mapping == "sqrt":
        d = -torch.sqrt(z)
    elif depth_mapping == "normalized":
        d = -z / max(float(z.max().item()), 1e-6)
    else:
        # Raw direction flip without any compression (default).
        d = -z
    if fg is not None:
        depth_relief = relief_from_depth(z, fg)
        if depth_relief is not None:
            d = d + DEPTH_RELIEF_GAIN * depth_relief
    if normal is not None and fg is not None:
        relief = relief_from_normal(normal, fg)
        if relief is not None:
            d = d + NORMAL_RELIEF_SIGN * NORMAL_RELIEF_GAIN * relief * fg.float()
    if depth_processing:
        d = _asym_bilateral(d, image, fg=fg)
        edge_map0 = _edge_suppress(d)
        d = _adaptive_blur(d, edge_map0)
        edge_map = _edge_suppress(d)
    else:
        edge_map = _edge_suppress(d)
    edge_map = apply_normal_edge(edge_map, normal)

    # Screen plane = metric screen-plane reference (median clamped metric depth
    # over the foreground region, else the full image): the warp's geometric
    # zero-plane and the meta convergence value.
    if convergence is None:
        if fg is not None:
            fg_mask = fg.bool()
            subj_vals = z[fg_mask] if int(fg_mask.sum().item()) >= 100 else z
        else:
            subj_vals = z
        convergence = float(_safe_quantile(subj_vals, 0.5))

    # d is mapped (raw: -z, log: -log z, sqrt: -sqrt z, normalized: -z/max z),
    # all in "large = near" direction. Anchor x on the screen plane in the same
    # mapped units before running the pop-out range expansion.
    if depth_mapping == "log":
        d_center = -torch.log(torch.tensor(max(convergence, eps))).to(d.device)
    elif depth_mapping == "sqrt":
        d_center = -torch.sqrt(torch.tensor(max(convergence, eps))).to(d.device)
    elif depth_mapping == "normalized":
        d_center = -convergence / max(float(z.max().item()), 1e-6)
    else:
        d_center = -convergence

    if range_expand:
        x = d - d_center                               # positive = near side
        near = torch.clamp(x, min=0.0)                 # pop-out side
        mid = torch.clamp(x, max=0.0)                  # protected mid-distance (slope 1)
        far_over = torch.clamp(-x - DEPTH_EXPAND_BAND, min=0.0)
        t = (far_over / DEPTH_EXPAND_BLEND).clamp(0.0, 1.0)
        far_extra = far_over * (DEPTH_EXPAND_FAR - 1.0) * t
        meta_final_depth = d_center + near * DEPTH_EXPAND_NEAR + mid - far_extra
        # Re-center the expanded range so the subject sits on the screen plane:
        # range expansion can push global stats far below the plane (e.g. heavy
        # far background), which would bias every warp shift in one direction.
        subj_mask = fg.bool() if fg is not None else torch.ones_like(d, dtype=torch.bool)
        _center_bias = float(meta_final_depth[subj_mask].mean()) - d_center
        meta_final_depth = meta_final_depth - _center_bias
        d = meta_final_depth - DEPTH_PUSH_BACK
    if gate_refine:
        d = _gate_residual(d, edge_map)
    # Keep processed depth anchored to the same screen plane as the strict
    # shift when range-expansion is off (alignment of scan/shift anchor).
    if not range_expand:
        subj_mask = fg.bool() if fg is not None else torch.ones_like(d, dtype=torch.bool)
        residual = float(d[subj_mask].mean()) - float(d_center)
        if abs(residual) > 0.0:
            d = d - residual
    edgeW = _edge_fade(image.shape[-1], device)

    left, right, masks = _warp_eyes(image, d, z, convergence, strength, edgeW,
                                   edge_map=edge_map, adaptive_reach=adaptive_reach,
                                   focal_px=focal_px, ipd_mm=ipd_mm,
                                   auto_strength=auto_strength,
                                   view_mode=view_mode,
                                   fill_gaps=fill_gaps)
    # Left/right consistency: where both eyes found a crossing, compare the
    # two picked source depths. Pixels where only one eye found one are the
    # silhouette-sliver exposure band and are counted as gaps, not mismatch.
    both_valid = masks["left_valid"] & masks["right_valid"]
    depth_diff = (masks["left_depth"] - masks["right_depth"]).abs()
    if both_valid.sum() > 0:
        consistency_mean = float(depth_diff[both_valid].mean())
        consistency_bad_pct = float((depth_diff[both_valid] > CONSISTENCY_BAD_THRESHOLD).float().mean() * 100.0)
    else:
        consistency_mean = 0.0
        consistency_bad_pct = 100.0
    hole = (~masks["left_valid"]) | (~masks["right_valid"])
    meta = {
        "convergence": convergence,
        "max_depth_m": max_depth_m,
        "left_valid": masks["left_valid"],
        "left_depth": masks["left_depth"],
        "right_valid": masks["right_valid"],
        "right_depth": masks["right_depth"],
        "left_disp": masks["left_disp"],
        "right_disp": masks["right_disp"],
        "disocclusion": hole,
        "final_depth": d,
        "consistency": {
            "mean": consistency_mean,
            "bad_pct": consistency_bad_pct,
            "hole_pct": float(hole.float().mean() * 100.0),
        },
    }
    return left, right, meta
