from __future__ import annotations

import math

import torch
import torch.nn.functional as F

try:
    from .depth_refine import apply_normal_edge, relief_from_normal, relief_from_depth
except ImportError:
    # 直接 import stereo 时（无父包），使用顶层模块。
    from depth_refine import apply_normal_edge, relief_from_normal, relief_from_depth

MIN_DEPTH_M = 0.02

# 总深度范围整形：以收敛平面（屏幕平面）为轴——
# 近端（d > c）按 DEPTH_NEAR_SLOPE 放大，中距离在保护带内保持斜率 1（不拉伸），
# 远端超出保护带后斜率降到 DEPTH_FAR_SLOPE（<1，视差幅度被压缩，避免远端过强）。
# 屏幕平面的位置不变；随后整体重心修正。
# 隐藏常量，不暴露为节点输入。
# 中距离保护带半径（归一化单位）：conv 以下 0.20 内 slope = 1，超出后按 DEPTH_FAR_SLOPE 压缩。
DEPTH_EXPAND_BAND = 0.20
# 平滑带宽：带边缘处的斜率从 1 到 DEPTH_FAR_SLOPE 用平滑阶梯过渡，避免可见断层。
DEPTH_EXPAND_BLEND = 0.10
# 近距离 pop-out 斜率：d > conv 时实际斜率为该值。
DEPTH_NEAR_SLOPE = 3.0
# 远端斜率：超出保护带后的斜率。<1 = 视差幅度压缩（当前值），>1 = 拉远。
# 远端物体（如远墙书架）的局部层次按该斜率保留。
DEPTH_FAR_SLOPE = 0.8

# 边缘带视差抑制上限：edge_map=1 处仍保留 (1-该值) 的视差。
# 过低会钉住剪影、损失主体轮廓立体感；过高会放宽背景渗入。隐藏常量。
EDGE_SUPPRESS_MAX = 0.7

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

# 度量视差安全上限：focal + baseline 模式下，单眼位移不超过图像较短边的该比例。
# 深度异常值（近端尖峰）会让 f*B/z 爆掉扫描宽度，必须限幅。上限放宽受填充
# 能力托底：四向 + 结构引导 + 多尺度填充能处理比单行插值更宽的暴露带。
# 隐藏常量。
METRIC_MAX_SHIFT_FRAC = 0.04

# warp 分块元素预算：单块扫描的 行 × 列 × 扫描宽度 上限。按元素而不是
# 列数分块，强视差/高分辨率下峰值显存不会失控。隐藏常量。
WARP_BLOCK_ELEMENTS = 8 << 20

# 遮挡孔洞填充：候选为四向最近的有效像素；深度与最远候选相差不超过该值
# （归一化单位）时视为同一层并加权混合，否则只保留最远（背景）一侧，避免
# 前景颜色渗入孔洞。隐藏常量。
HOLE_FILL_BLEND_DEPTH = 0.05

# 结构引导：平滑后的颜色梯度能量相对该参考值归一，梯度大的一轴（与延拓
# 方向正交的结构）权重被压低。只影响多侧候选的加权，不会把候选降为零。
# 隐藏常量。
HOLE_FILL_STRUCT_REF = 0.03
HOLE_FILL_STRUCT_SIGMA = 2.0

# 多尺度填充：孔洞带宽（四向最近有效像素的最小距离，约等于宽度的一半）
# 超过该像素数时启用金字塔。先把宽孔洞在半分辨率上闭合，再逐层上采样修正，
# 避免一条长带只剩线性渐变。层级数受控于图像最小边。隐藏常量。
HOLE_FILL_MULTISCALE_BAND_PX = 20.0
HOLE_FILL_MULTISCALE_LEVELS = 3

# 可信交点判断线：相邻采样列的单眼位移差超过该像素数时，视为跨越深度断层的
# 虚假交点（线性插值无法跨过跳变）。判断线随全场最大位移缩放：
# 0.25 × max|a|，下限 2 px（小图/弱效果保持原行为），上限 16 px（大图/强效果
# 避免把合法轮廓斜坡误判为断层）。上限必须与 METRIC_MAX_SHIFT_FRAC 同步：
# 位移上限 4% 时 4K 短边对应约 86 px，0.25 系数给出 21 px，过小的上限会把
# 合法斜坡整片拒绝。隐藏常量。
ROOT_JUMP_FRAC = 0.25
ROOT_JUMP_MIN_PX = 2.0
ROOT_JUMP_MAX_PX = 16.0

# 挖空预算：整张图被拒绝的比例超过该值时，把判断线放宽一倍重扫一次，
# 避免噪点深度整片被填。只放宽、不全部信任（全部信任会让假交点重新回来）。
HOLE_BUDGET_FRAC = 0.05
HOLE_BUDGET_RELAX = 2.0

# 标定路线的屏幕平面（平面放置距离，米）。
# 自动值夹紧在 0.5-4 m（人像/室内 + AR 房间）；手动 screen_distance_m 允许 0.2-10 m。
SCREEN_DISTANCE_AUTO_MIN_M = 0.5
SCREEN_DISTANCE_AUTO_MAX_M = 4.0
SCREEN_DISTANCE_MIN_M = 0.2
SCREEN_DISTANCE_MAX_M = 10.0

# 无焦距路线（虚拟度量）的默认值：屏幕距离与虚拟深度范围（米）。
VIRTUAL_SCREEN_DISTANCE_M = 1.0
VIRTUAL_NEAR_M = 0.3
VIRTUAL_FAR_M = 10.0

# 与 web/xr_viewer.js 的默认屏幕尺寸保持一致，用于无焦距路线的等效焦距：
# 竖图固定 1.13 m 高，横图宽度封顶 1.6 m。
VIEWER_FRAME_H_M = 1.13
VIEWER_LANDSCAPE_MAX_W_M = 1.6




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


def _percentile_depth_and_range(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalize metric depth to [0,1] and return the stretch's log-depth range.

    1%-98% percentile stretch over the whole image: flat scenes collapse to
    ~0.5 (no parallax), outliers/sky don't compress the subject. The map is
    continuous across the silhouette (no mask boundary), so it never creates a
    jagged contour or an amplified disocclusion halo. Subject relief is added
    separately as a feathered high-pass (relief_from_depth), not by re-banding.

    The (lo, hi) pair is the affine map's log-depth range. Callers that need
    metric depth back (focal-length parallax) invert src = lo + d*(hi-lo).
    """
    src = -torch.log(z)
    q = torch.tensor([0.01, 0.98], device=z.device)
    lo, hi = _safe_quantile(src, q)
    if hi - lo < 1e-4:
        return torch.full_like(z, 0.5), lo, hi
    d = (src - lo) / (hi - lo)        # larger src = nearer
    return d.clamp_(0.0, 1.0), lo, hi


def _percentile_depth(z: torch.Tensor) -> torch.Tensor:
    """Normalized depth only; see _percentile_depth_and_range for the transform."""
    return _percentile_depth_and_range(z)[0]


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
    d = _percentile_depth(z)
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


def _jump_tolerance(max_shift_px: float) -> float:
    """Trust line for the crossing scan, scaled by the largest shift on screen.

    25% of the maximum shift, clamped to 2-16 px. The floor keeps small images
    and weak parallax at the old behavior; the ceiling stops a high-resolution
    or strong-parallax frame from rejecting valid contour ramps as
    discontinuities, and it is raised together with METRIC_MAX_SHIFT_FRAC so
    the two limits stay in step.
    """
    return min(max(ROOT_JUMP_FRAC * float(max_shift_px), ROOT_JUMP_MIN_PX),
               ROOT_JUMP_MAX_PX)


def _scan_eye(off_src: torch.Tensor, d_src: torch.Tensor, t: torch.Tensor,
              reach: int, w: int, u: torch.Tensor,
              jump_tol: float = ROOT_JUMP_MIN_PX) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Occlusion-aware crossing scan for one block of rows.

    Returns (source_x, has_crossing, picked_depth) per (block-row, column):
    the float source column, whether a trusted crossing was found, and the
    source depth at that crossing (nearer = 1).

    A crossing is trusted only when the shift changes gradually across its tap
    pair (|jump| <= jump_tol): a depth discontinuity makes the linear
    interpolation produce a root that does not exist, which would paint
    foreground into the exposed band. Untrusted intervals are dropped, so
    those pixels come back as holes and the caller fills them from the
    surrounding background.
    """
    t_view = t.view(1, 1, -1)
    e = t_view + off_src
    e0, e1 = e[..., :-1], e[..., 1:]
    den = (e1 - e0)
    cross = (e0 * e1 <= 0.0) & (den.abs() > 1e-5)            # (hb, W, T-1)
    # A tap pair that straddles a depth discontinuity yields a false root:
    # linear interpolation cannot cross the jump, so the sampled source blends
    # foreground into the exposed band. Only intervals whose shift changes
    # gradually are trusted; the rest stay holes for the background fill.
    jump = (off_src[..., 1:] - off_src[..., :-1]).abs()
    f = (-e0 / den).clamp(0.0, 1.0)
    t_idx = torch.arange(2 * reach, device=off_src.device, dtype=torch.float32)
    root_t = (t_idx.view(1, 1, -1) + f) - reach               # (hb, W, T-1)
    d_root = d_src[..., :-1] + f * (d_src[..., 1:] - d_src[..., :-1])
    score = torch.where(cross & (jump <= jump_tol), d_root,
                        torch.full_like(d_root, -1e9))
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
    p90 = _safe_quantile(nz, 0.90)
    w = _smoothstep(g / max(p90, 1e-6), 0.35, 0.85)
    return _gaussian_blur(w, sigma=4.0, kernel_size=width)


def _nearest_axis(valid: torch.Tensor, dim: int):
    """Nearest valid neighbour on both sides of every pixel, along one axis.

    Returns (lo_idx, lo_dist, hi_idx, hi_dist) with the shape of `valid`.
    lo_idx is -1 where no valid pixel precedes the position; hi_idx is the
    axis length where none follows. Distances are in pixels (0 on a valid
    pixel, the axis length when that side has nothing).

    Both scans are cumulative reductions, so the result is independent of any
    blocking the caller may apply; the whole pass is linear in the pixels.
    """
    v = valid.movedim(dim, -1)
    length = v.shape[-1]
    pos = torch.arange(length, device=valid.device, dtype=torch.int64).expand_as(v)
    lo = torch.cummax(torch.where(v, pos, torch.full_like(pos, -1)), dim=-1).values
    far = torch.full_like(pos, length)
    # Reverse scan: a forward cummin over the flipped indices keeps the
    # nearest (smallest original index) valid pixel to the right.
    hi = torch.cummin(
        torch.where(v.flip(-1), pos.flip(-1), far), dim=-1
    ).values.flip(-1)
    lo_dist = torch.where(lo >= 0, pos - lo, far).to(torch.float32)
    hi_dist = torch.where(hi < length, hi - pos, far).to(torch.float32)
    return (lo.movedim(-1, dim), lo_dist.movedim(-1, dim),
            hi.movedim(-1, dim), hi_dist.movedim(-1, dim))


def _structural_energy(guide: torch.Tensor, valid: torch.Tensor,
                       sigma: float = HOLE_FILL_STRUCT_SIGMA,
                       kernel_size: int = 7):
    """Smoothed |dI/dx| and |dI/dy| over the valid region.

    The fill extends along the low-gradient axis: a vertical edge (high
    |dI/dx|) down-weights the left/right candidates, a horizontal edge
    down-weights the up/down ones. Gradients touching a hole are dropped, so
    the identity sample inside the hole cannot fake an edge.
    """
    gx = (guide[:, :, 1:] - guide[:, :, :-1]).abs().mean(0)
    gy = (guide[:, 1:, :] - guide[:, :-1, :]).abs().mean(0)
    gx = torch.where(valid[:, :-1] & valid[:, 1:], gx, torch.zeros_like(gx))
    gy = torch.where(valid[:-1, :] & valid[1:, :], gy, torch.zeros_like(gy))
    ex = F.pad(gx.unsqueeze(0), (0, 1, 0, 0))[0]
    ey = F.pad(gy.unsqueeze(0), (0, 0, 0, 1))[0]
    return (_gaussian_blur(ex, sigma=sigma, kernel_size=kernel_size),
            _gaussian_blur(ey, sigma=sigma, kernel_size=kernel_size))


def _fill_disocclusion(warped: torch.Tensor, valid: torch.Tensor,
                       picked_depth: torch.Tensor,
                       guide: torch.Tensor | None = None) -> torch.Tensor:
    """Fill the exposed band from the background that borders it.

    A pixel with no crossing keeps its identity sample, which is the occluding
    surface rather than the background behind it. Each hole borrows the
    nearest valid pixel on all four sides (left, right, up, down). Candidates
    at the far end of the band are trusted: one whose picked depth exceeds the
    farthest candidate by more than HOLE_FILL_BLEND_DEPTH is the occluder and
    is dropped, so no foreground colour leaks in. The survivors are blended by
    inverse distance, which keeps the background gradient across the band.

    guide (C, H, W) is the warped image itself when available. Its gradient
    energy weights the four directions, so the band extends along the local
    structure instead of always along the row. Sides farther than twice the
    closest one are dropped, so a band closed by its near side is not pulled
    towards a distant colour. alpha and other auxiliary channels pass
    guide=None and keep the plain distance blend.

    Returns a new (C, H, W) tensor; `valid` and `picked_depth` are (H, W),
    `picked_depth` nearer = 1.
    """
    h, w = valid.shape
    if w < 2 or h < 1:
        return warped

    idx_l, dist_l, idx_r, dist_r = _nearest_axis(valid, 1)
    idx_u, dist_u, idx_d, dist_d = _nearest_axis(valid, 0)
    # A missing side reports the axis length as its distance, so one
    # comparison marks availability for all four candidates.
    dists = torch.stack([dist_l, dist_r, dist_u, dist_d])            # (4, H, W)
    limits = torch.tensor([w, w, h, h], dtype=dists.dtype,
                          device=dists.device).view(4, 1, 1)
    avail = dists < limits
    idxs = [idx_l, idx_r, idx_u, idx_d]
    gather_dims = [2, 2, 1, 1]        # in (C, H, W)
    depth_dims = [1, 1, 0, 0]         # in (H, W)
    clamp_max = [w - 1, w - 1, h - 1, h - 1]

    depths = torch.stack([
        torch.gather(picked_depth, depth_dims[k],
                     idxs[k].clamp(0, clamp_max[k]))
        for k in range(4)
    ])
    # Anchor on the farthest candidate; a nearer neighbour is the occluder and
    # must never be painted into the exposed band.
    anchor = torch.where(avail, depths, torch.full_like(depths, float("inf"))).min(0).values
    keep_c = avail & (depths - anchor.unsqueeze(0) <= HOLE_FILL_BLEND_DEPTH)

    weights = keep_c.to(dists.dtype) / (dists + 1.0)
    # Drop the sides that sit far beyond the closest one: a band closed by the
    # near side must not be pulled towards a distant colour, and a 4x4 hole
    # keeps all four sides while a row-wide band keeps only the rows.
    d_near = torch.where(keep_c, dists, torch.full_like(dists, float("inf"))).min(0).values
    weights = torch.where(dists <= d_near.unsqueeze(0) * 2.0 + 1.0, weights,
                          torch.zeros_like(weights))

    if guide is not None:
        ex, ey = _structural_energy(guide, valid)
        w_h = (1.0 / (1.0 + ex / HOLE_FILL_STRUCT_REF)).unsqueeze(0)
        w_v = (1.0 / (1.0 + ey / HOLE_FILL_STRUCT_REF)).unsqueeze(0)
        weights = torch.cat([weights[:2] * w_h, weights[2:] * w_v], dim=0)

    den = weights.sum(0)
    blended = torch.zeros_like(warped)
    for k in range(4):
        idx = idxs[k].clamp(0, clamp_max[k])
        if gather_dims[k] == 2:
            col = torch.gather(warped, 2, idx.unsqueeze(0).expand_as(warped))
        else:
            col = torch.gather(warped, 1, idx.unsqueeze(0).expand_as(warped))
        blended += col * weights[k].unsqueeze(0)

    fill = blended / den.clamp(min=1e-8).unsqueeze(0)
    untouched = (valid | ~avail.any(0)).unsqueeze(0)
    return torch.where(untouched, warped, fill)


def _hole_band(valid: torch.Tensor) -> torch.Tensor:
    """Distance from every pixel to the nearest valid pixel on any side."""
    _, dl, _, dr = _nearest_axis(valid, 1)
    _, du, _, dd = _nearest_axis(valid, 0)
    return torch.minimum(torch.minimum(dl, dr), torch.minimum(du, dd))


def _downsample_fill_inputs(warped: torch.Tensor, valid: torch.Tensor,
                            picked_depth: torch.Tensor,
                            guide: torch.Tensor | None):
    """Half-resolution copies. A coarse pixel stays valid only when all four
    of its taps are valid, so the band never shrinks across levels."""
    w4 = valid.to(warped.dtype).view(1, 1, *valid.shape)
    den = F.avg_pool2d(w4, 2)
    num = F.avg_pool2d(warped.unsqueeze(0) * w4, 2)
    color = num / den.clamp(min=1e-8)
    empty = den.min() < 1e-8
    size = den.shape[-2:]
    if empty:
        # A fully invalid coarse pixel has no colour of its own; the bilinear
        # value keeps the pyramid free of black seeds until the fill runs.
        clean = F.interpolate(warped.unsqueeze(0), size=size, mode="bilinear",
                              align_corners=False)
        color = torch.where(den > 1e-8, color, clean)
    d2 = (F.avg_pool2d(picked_depth.view(1, 1, *picked_depth.shape) * w4, 2)
          / den.clamp(min=1e-8))
    g2 = None
    if guide is not None:
        g2 = F.avg_pool2d(guide.unsqueeze(0) * w4, 2) / den.clamp(min=1e-8)
        if empty:
            gclean = F.interpolate(guide.unsqueeze(0), size=size,
                                   mode="bilinear", align_corners=False)
            g2 = torch.where(den > 1e-8, g2, gclean)
        g2 = g2[0]
    return (color[0], (den >= 0.999).squeeze(0).squeeze(0),
            d2.squeeze(0).squeeze(0), g2)


def _fill_multiscale(warped: torch.Tensor, valid: torch.Tensor,
                     picked_depth: torch.Tensor,
                     guide: torch.Tensor | None = None,
                     levels: int = HOLE_FILL_MULTISCALE_LEVELS) -> torch.Tensor:
    """Coarse-to-fine fill: close the band at half resolution first.

    A wide band has no usable neighbour inside the row, so the single pass can
    only draw a line between its two ends. Halving the resolution also halves
    the band, which lets the four-way fill reach real background on both
    sides; each coarser result seeds the next finer level. Only pixels that are
    still holes at that level are replaced, so valid content is never touched.
    """
    pyramid = []
    c, v, d, g = warped, valid, picked_depth, guide
    for _ in range(max(1, levels) - 1):
        if min(c.shape[-2:]) < 8:
            break
        c, v, d, g = _downsample_fill_inputs(c, v, d, g)
        if min(c.shape[-2:]) < 4:
            break
        pyramid.append((c, v, d, g))
    if not pyramid:
        return _fill_disocclusion(warped, valid, picked_depth, guide)

    base = _fill_disocclusion(*pyramid[-1])
    for c, v, d, g in reversed(pyramid[:-1]):
        up = F.interpolate(base.unsqueeze(0), size=c.shape[-2:], mode="bilinear",
                           align_corners=False)[0]
        base = _fill_disocclusion(torch.where(v.unsqueeze(0), c, up), v, d, g)
    up = F.interpolate(base.unsqueeze(0), size=warped.shape[-2:], mode="bilinear",
                       align_corners=False)[0]
    seed = torch.where(valid.unsqueeze(0), warped, up)
    return _fill_disocclusion(seed, valid, picked_depth, guide)


def _fill_holes(warped: torch.Tensor, valid: torch.Tensor,
                picked_depth: torch.Tensor,
                guide: torch.Tensor | None = None) -> torch.Tensor:
    """Single pass for ordinary bands, coarse-to-fine for wide ones."""
    if bool(valid.all()) or not bool(valid.any()):
        return warped
    if float(_hole_band(valid).max()) < HOLE_FILL_MULTISCALE_BAND_PX:
        return _fill_disocclusion(warped, valid, picked_depth, guide)
    return _fill_multiscale(warped, valid, picked_depth, guide)


def _scan_block_rows(h: int, w: int, r0: int, a: torch.Tensor,
                     max_rows: int,
                     element_budget: int = WARP_BLOCK_ELEMENTS) -> tuple[int, int]:
    """Rows and scan reach for one warp block, bounded by element count.

    The row count starts from the column budget (`max_rows`); when the scan
    width T grows, the block shrinks so hb*w*T stays under element_budget.
    The reach is recomputed for the shrunk block, so it still covers every
    crossing while keeping the peak tensor size bounded.
    """
    r1 = min(r0 + max_rows, h)
    block_max = float(a[r0:r1].abs().max().item())
    reach = int(block_max) + 2
    T = 2 * reach + 1
    allowed = max(1, element_budget // max(w * T, 1))
    if r1 - r0 > allowed:
        r1 = r0 + allowed
        block_max = float(a[r0:r1].abs().max().item())
        reach = int(block_max) + 2
    return r1, reach


def _warp_eyes(image: torch.Tensor, d: torch.Tensor, strength: float,
               conv: float, edgeW: torch.Tensor, chunk_rows: int | None = None,
               edge_map: torch.Tensor | None = None,
               shift_px: torch.Tensor | None = None,
               aux: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Occlusion-aware inverse gather for both eyes, sharing the row-wise gathers.

    For each output column u, solve  e(t) = t + a(u+t) = 0  over the disparity
    span and keep the crossing with the NEAREST (largest) depth — that is what
    occlusion means. a is the signed left-eye shift (strength or metric).
    Ported from the reference app's offset-search + Newton refine, done in one
    vectorised scan (still image, no temporal).

    edge_map (a 0..1 ramp, high along hard depth boundaries) is only an
    auxiliary stabiliser: it shrinks the shift near silhouettes so the crossing
    scan has less work to do.

    shift_px replaces the strength-based shift with an explicit signed
    left-eye displacement map in pixels (focal-length mode). The right eye is
    its negation, as with the strength path.

    The trust line for rejecting false crossings scales with the largest shift
    (2-16 px). If the gate leaves more than HOLE_BUDGET_FRAC of the image as
    holes, the line is relaxed once (doubled, capped at 16 px) and the scan is
    repeated; the effective values are reported in masks["jump_tol_px"] and
    masks["jump_tol_relaxed"].

    aux (C, H, W), e.g. an alpha channel, is warped with the same per-eye
    coordinates and the same hole fill, so transparency follows the parallax.
    Its warped copies come back as masks["left_aux"] / masks["right_aux"].

    Returns (left, right, masks) with masks = {"left_valid", "left_depth",
    "right_valid", "right_depth"} — valid is True where a trusted crossing was
    found, depth is the picked source depth (nearer = 1). Pixels with no
    trusted crossing are the exposure band behind the silhouette; the returned
    images fill them from the bordering background (see _fill_disocclusion,
    which uses the warped image itself as the structural guide; bands wider
    than the multiscale threshold are closed coarse-to-fine first) while the
    masks still report the exposed band.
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
    if shift_px is None:
        a = 0.5 * strength * span * (d - conv) * edgeW.view(1, w)   # (H, W)
    else:
        a = shift_px * edgeW.view(1, w)
    a = a * (1.0 - EDGE_SUPPRESS_MAX * edge_map)

    u = torch.arange(w, device=device)
    a_flat = a.reshape(-1)
    d_flat = d.reshape(-1)

    x_final_l = torch.empty(h, w, device=device)
    x_final_r = torch.empty(h, w, device=device)
    valid_l = torch.zeros(h, w, device=device, dtype=torch.bool)
    valid_r = torch.zeros(h, w, device=device, dtype=torch.bool)
    depth_l = torch.zeros(h, w, device=device)
    depth_r = torch.zeros(h, w, device=device)
    rows = torch.arange(h, device=device)

    # The trust line and the hole budget are image-global so the result stays
    # independent of the row-chunk size (see the per-row equivalence test).
    jump_tol = _jump_tolerance(float(a.abs().max().item()))
    jump_relaxed = False
    for _attempt in range(2):
        if _attempt > 0:
            # One relaxation only: double the line before the second scan so
            # the reported value matches the scan that produced the result.
            jump_tol = min(jump_tol * HOLE_BUDGET_RELAX, ROOT_JUMP_MAX_PX)
            jump_relaxed = True
        r0 = 0
        while r0 < h:
            # Rows are capped by both the column budget and hb*w*T element
            # budget; the reach is recomputed when the block shrinks.
            r1, reach = _scan_block_rows(h, w, r0, a, chunk_rows)
            hb = r1 - r0
            T = 2 * reach + 1
            ti = torch.arange(-reach, reach + 1, device=device)   # long (indexing)
            t = ti.float()                                        # float (e math)
            xs = (u.view(-1, 1) + ti.view(1, -1)).clamp(0, w - 1)  # (W, T)
            gi = rows[r0:r1].view(hb, 1, 1) * w + xs.view(1, w, T)  # (hb, W, T)
            off_src = a_flat[gi]                                  # (hb, W, T)
            d_src = d_flat[gi]                                    # (hb, W, T)

            x_final_l[r0:r1], valid_l[r0:r1], depth_l[r0:r1] = _scan_eye(
                off_src, d_src, t, reach, w, u, jump_tol)
            x_final_r[r0:r1], valid_r[r0:r1], depth_r[r0:r1] = _scan_eye(
                -off_src, d_src, t, reach, w, u, jump_tol)
            r0 = r1

        # Hole budget: if the gate rejected too much of the image, relax the
        # line once instead of trusting every crossing (which brings the fake
        # roots back). This is global, so chunking cannot change the result.
        hole_frac = float((((~valid_l) | (~valid_r)).float().mean()))
        if hole_frac <= HOLE_BUDGET_FRAC or jump_tol >= ROOT_JUMP_MAX_PX:
            break

    gy = (torch.arange(h, device=device, dtype=torch.float32).view(-1, 1).expand(h, w)
          * 2.0 / max(h - 1, 1)) - 1.0

    outs = []
    aux_outs = []
    for x_final, valid, picked in (
        (x_final_l, valid_l, depth_l),
        (x_final_r, valid_r, depth_r),
    ):
        gx = (x_final * 2.0 / max(w - 1, 1)) - 1.0
        grid = torch.stack([gx, gy], -1).unsqueeze(0)        # (1, H, W, 2)
        out = F.grid_sample(image.unsqueeze(0).float(), grid, mode="bilinear",
                            padding_mode="border", align_corners=True)[0]
        out = _fill_holes(out, valid, picked, guide=out)
        outs.append(out.clamp_(0.0, 1.0))
        if aux is not None:
            a = F.grid_sample(aux.unsqueeze(0).float(), grid, mode="bilinear",
                              padding_mode="border", align_corners=True)[0]
            a = _fill_holes(a, valid, picked)
            aux_outs.append(a.clamp_(0.0, 1.0))
    masks = {"left_valid": valid_l, "left_depth": depth_l,
             "right_valid": valid_r, "right_depth": depth_r,
             "jump_tol_px": jump_tol, "jump_tol_relaxed": jump_relaxed}
    if aux_outs:
        masks["left_aux"], masks["right_aux"] = aux_outs[0], aux_outs[1]
    return outs[0], outs[1], masks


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


def _z_from_normalized(d: torch.Tensor, depth_lo: torch.Tensor,
                       depth_hi: torch.Tensor) -> torch.Tensor:
    """Metric depth of a normalized-depth value (inverse percentile map)."""
    return torch.exp(-(depth_lo + d * (depth_hi - depth_lo)))


def _normalized_from_z(z: float, depth_lo: torch.Tensor,
                       depth_hi: torch.Tensor) -> float:
    """Normalized depth of a metric depth (forward percentile map, scalar)."""
    span = float(depth_hi - depth_lo)
    if abs(span) < 1e-8:
        return 0.5
    return (-math.log(max(float(z), MIN_DEPTH_M)) - float(depth_lo)) / span


def _viewer_default_focal(h: int, w: int) -> float:
    """Equivalent focal in source pixels for the viewer's default screen size.

    Mirrors web/xr_viewer.js: portrait keeps a 1.13 m screen height, landscape
    caps the width at 1.6 m. Using the same rule keeps the no-focal route's
    default framing unchanged.
    """
    aspect = w / max(h, 1)
    screen_h = VIEWER_FRAME_H_M
    screen_w = screen_h * aspect
    if aspect >= 1.0 and screen_w > VIEWER_LANDSCAPE_MAX_W_M:
        screen_w = VIEWER_LANDSCAPE_MAX_W_M
        screen_h = screen_w / aspect
    return h / max(screen_h, 1e-6)


def _virtual_depth(d: torch.Tensor, convergence: float, screen_m: float,
                   near_m: float, far_m: float) -> torch.Tensor:
    """Map normalized depth to a chosen virtual metric range.

    The subject median (convergence) maps exactly to screen_m; d=1 maps to
    near_m and d=0 maps to far_m, each side on a log scale. This is the
    no-focal counterpart of the metric depth axis: a controlled, self-consistent
    world scale instead of an arbitrary strength.
    """
    c = min(max(float(convergence), 0.05), 0.95)
    near = min(max(float(near_m), MIN_DEPTH_M), screen_m * 0.95)
    far = max(float(far_m), screen_m * 1.05)
    t = d.clamp(0.0, 1.0)
    near_t = ((t - c) / (1.0 - c)).clamp(min=0.0)
    far_t = ((c - t) / c).clamp(min=0.0)
    z_near = screen_m * (near / screen_m) ** near_t
    z_far = screen_m * (far / screen_m) ** far_t
    return torch.where(t >= c, z_near, z_far)


def _disparity_shift(z: torch.Tensor, screen_m: float, focal_px: float,
                     baseline_mm: float, max_depth_m: float,
                     span: int) -> torch.Tensor:
    """Per-eye disparity in source pixels for a metric or virtual depth map."""
    z = z.clamp(MIN_DEPTH_M, max_depth_m)
    screen = max(float(screen_m), MIN_DEPTH_M)
    shift = 0.5 * float(focal_px) * (baseline_mm / 1000.0) * (1.0 / z - 1.0 / screen)
    cap = METRIC_MAX_SHIFT_FRAC * span
    return shift.clamp_(-cap, cap)


def _metric_shift(d: torch.Tensor, depth_lo: torch.Tensor, depth_hi: torch.Tensor,
                  convergence: float, focal_px: float, baseline_mm: float,
                  max_depth_m: float, span: int) -> torch.Tensor:
    """Per-eye disparity in input pixels from a focal length and a baseline.

    Parallel-camera geometry: the total disparity between the eyes is f*B/z,
    so at metric depth z the signed half-shift is
    0.5*f*B*(1/z - 1/z_conv), where z_conv is the metric depth of the screen
    plane. The depth is recovered from the same log-percentile transform that
    built d, so relief and smoothing carry through. The calibrated pipeline
    skips range expansion and passes an explicit screen distance to
    _disparity_shift, so this wrapper is only for callers that know the
    normalized convergence.
    """
    z = _z_from_normalized(d, depth_lo, depth_hi)
    screen = math.exp(-(float(depth_lo) + convergence * float(depth_hi - depth_lo)))
    return _disparity_shift(z, screen, focal_px, baseline_mm, max_depth_m, span)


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
    focal_px: float | None = None,
    baseline_mm: float = 0.0,
    alpha: torch.Tensor | None = None,
    screen_distance_m: float = 0.0,
    virtual_near_m: float = VIRTUAL_NEAR_M,
    virtual_far_m: float = VIRTUAL_FAR_M,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Warp one view into rectified left/right images from metric depth.

    Normalized-disparity model:
      - depth -> robust global percentile [0,1] (1=near, 0=far), continuous
        across the silhouette; subject relief added as a feathered high-pass
      - asymmetric RGB-guided bilateral refine (background-only smoothing; with
        an explicit foreground mask, foreground borrows only from foreground)
      - edge-adaptive Gaussian (interior full smooth, silhouettes keep their
        depth so the contour stays crisp)
      - range expansion around the screen plane (auto: subject median;
        explicit value kept): the near side is multiplied, the mid-distance
        stays at slope 1 inside a protection band, and the far side is
        compressed beyond the band (slope < 1); the range is then re-centered
        on the subject
      - per-pixel shift = eye * 0.5 * strength * (d - convergence), solved
        occlusion-aware (nearest-depth crossing wins); with a focal length and
        a stereo baseline the shift comes from f*B*(1/z - 1/D); without a
        focal length a chosen virtual range supplies z (self-consistent, the
        world scale is a choice)

    Args:
        image: (3, H, W) float in [0, 1].
        depth: (H, W) metric depth, meters. inf/NaN (sky) clamped to max_depth_m.
        strength: nominal disparity scale as a fraction of the shorter image
            dimension (0.004 weak / 0.006 mid / 0.009 strong). Range expansion
            multiplies the near side, so the effective peak disparity can
            exceed this nominal value.
        convergence: depth (0=far, 1=near) that sits exactly on the screen
            plane; nearer pops out, farther recedes. None = auto (median of the
            final normalized depth over the foreground region).
        max_depth_m: clamp for sky/void depth. None = auto (99th percentile of
            finite depth, clamped to 5-500m).
        fg: optional foreground mask (H, W), bool/float; the subject region
            for bilateral foreground protection and the auto screen-plane estimation.
            None = whole image.
        normal: (H, W, 3) unit normal from MoGe (optional, ignored by other backends) — when provided,
            its direction discontinuity is fused into the warp edge suppression to sharpen silhouette transitions.
        depth_processing: when False, skips the RGB-guided bilateral /
            edge-adaptive-blur preparation chain (percentile normalization and
            normal fusion still apply). The normal fusion at the warp stage always applies.
        range_expand: when False, skips the range-expansion + center-bias preparation
            (the warp uses the percentile-normalized depth directly). Ignored in
            metric parallax mode: f*B/z needs the depth axis untouched.
        focal_px: focal length in source-image pixels, or None. With
            baseline_mm > 0 the per-eye shift is derived from the physical
            stereo geometry instead of `strength`; `strength` is ignored.
        baseline_mm: physical interocular distance in millimeters. 0 = off
            (strength-based relative parallax).
        alpha: optional (H, W) alpha channel. It is warped with the same
            per-eye coordinates as the RGB content; the warped copies are
            returned as meta["alpha_left"] / meta["alpha_right"].
        screen_distance_m: plane placement in meters. 0 = auto (metric: subject
            plane clamped to 0.5-4 m; no focal: 1 m). The calibration is valid
            when the viewer uses this distance and meta["display"]["focal_px"].
        virtual_near_m / virtual_far_m: virtual depth range used when the
            backend has no focal length; the subject plane maps to the screen
            distance. Ignored by the metric route.

    Returns (left, right, meta) where meta carries the convergence,
    max_depth_m, per-eye valid masks, the left/right consistency stats and the
    display contract (meta["display"], None in the legacy relative mode).
    """
    if max_depth_m is None:
        max_depth_m = auto_max_depth_m(depth)

    device = image.device

    z = depth.to(device, dtype=torch.float32)
    z = torch.where(torch.isfinite(z), z, torch.full_like(z, max_depth_m))
    z = z.clamp(min=MIN_DEPTH_M, max=max_depth_m)

    d, depth_lo, depth_hi = _percentile_depth_and_range(z)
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

    # Screen plane comes from the depth actually used for the warp (post
    # enhancement and smoothing), not from the raw percentile depth.
    #
    # Calibrated routes need an untouched depth axis: range expansion and the
    # far-disparity knee both remap d. Skip them so the screen plane is the
    # plane the viewer is told to use; the shift cap bounds extreme values.
    has_focal = bool(focal_px and focal_px > 0)
    metric = has_focal and baseline_mm > 0
    virtual = (not has_focal) and baseline_mm > 0
    calibrated = metric or virtual
    if convergence is None:
        convergence = _subject_median(d, fg)
    if range_expand and not calibrated:
        x = d - convergence                            # positive = near side
        near = torch.clamp(x, min=0.0)                 # pop-out side
        mid = torch.clamp(x, max=0.0)                  # protected mid-distance (slope 1)
        far_over = torch.clamp(-x - DEPTH_EXPAND_BAND, min=0.0)
        t = (far_over / DEPTH_EXPAND_BLEND).clamp(0.0, 1.0)
        far_extra = far_over * (DEPTH_FAR_SLOPE - 1.0) * t
        shaped_depth = convergence + near * DEPTH_NEAR_SLOPE + mid - far_extra
        # Re-center the reshaped range so the subject sits on the screen plane:
        # the shaping can push global stats far below the plane (e.g. heavy
        # far background), which would bias every warp shift in one direction.
        subj_mask = fg.bool() if fg is not None else (d > 0.5)
        if subj_mask.sum().item() >= 100:
            center_bias = float(shaped_depth[subj_mask].mean()) - convergence
        else:
            center_bias = float(shaped_depth.mean()) - convergence
        d = shaped_depth - center_bias
    if not calibrated:
        d = _compress_far_disparity(d, convergence)
    edgeW = _edge_fade(image.shape[-1], device)

    display = None
    shift_px = None
    if calibrated:
        span = min(image.shape[-2], image.shape[-1])
        if metric:
            # The subject plane is a real metric depth; auto D keeps it inside a
            # comfortable range, a manual D wins up to the wider manual bounds.
            z_conv = math.exp(-(float(depth_lo) + convergence * float(depth_hi - depth_lo)))
            z_conv = min(max(z_conv, MIN_DEPTH_M), max_depth_m)
            if screen_distance_m and screen_distance_m > 0:
                screen_m = min(max(float(screen_distance_m), SCREEN_DISTANCE_MIN_M),
                               SCREEN_DISTANCE_MAX_M)
            else:
                screen_m = min(max(z_conv, SCREEN_DISTANCE_AUTO_MIN_M),
                               SCREEN_DISTANCE_AUTO_MAX_M)
            z_eff = _z_from_normalized(d, depth_lo, depth_hi)
            screen_focal = float(focal_px)
            # Report the normalized depth of the actual screen plane.
            convergence = _normalized_from_z(screen_m, depth_lo, depth_hi)
            route = "metric"
        else:
            screen_m = float(screen_distance_m) if (screen_distance_m and screen_distance_m > 0) \
                else VIRTUAL_SCREEN_DISTANCE_M
            screen_m = min(max(screen_m, SCREEN_DISTANCE_MIN_M), SCREEN_DISTANCE_MAX_M)
            z_eff = _virtual_depth(d, convergence, screen_m, virtual_near_m, virtual_far_m)
            screen_focal = _viewer_default_focal(d.shape[0], d.shape[1])
            route = "virtual_metric"
        shift_px = _disparity_shift(z_eff, screen_m, screen_focal, baseline_mm,
                                    max_depth_m if metric else max(max_depth_m, float(virtual_far_m)),
                                    span)
        display = {
            "route": route,
            "distance_m": screen_m,
            "focal_px": screen_focal,
            "width": int(d.shape[1]),
            "height": int(d.shape[0]),
            "baseline_mm": float(baseline_mm),
        }
        display["fov_h_deg"] = math.degrees(
            2.0 * math.atan(display["width"] / (2.0 * screen_focal)))
        display["fov_v_deg"] = math.degrees(
            2.0 * math.atan(display["height"] / (2.0 * screen_focal)))
    aux = None
    if alpha is not None:
        aux = alpha.to(device, dtype=torch.float32)
        if aux.shape != d.shape:
            aux = F.interpolate(aux.reshape(1, 1, *aux.shape), size=d.shape,
                                mode="bilinear", align_corners=False)[0, 0]
        aux = aux.clamp(0.0, 1.0).reshape(1, *d.shape)
    left, right, masks = _warp_eyes(image, d, strength, convergence, edgeW,
                                    edge_map=edge_map, shift_px=shift_px,
                                    aux=aux)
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
        "disocclusion": hole,
        "final_depth": d,
        "parallax": {
            "mode": "metric" if metric else ("virtual_metric" if virtual else "relative"),
            "focal_px": float(focal_px) if has_focal else None,
            "baseline_mm": float(baseline_mm),
            "max_shift_px": float(shift_px.abs().max()) if shift_px is not None else None,
            "range_expand_skipped": bool(calibrated and range_expand),
            "virtual_near_m": float(virtual_near_m) if virtual else None,
            "virtual_far_m": float(virtual_far_m) if virtual else None,
            "jump_tol_px": masks.get("jump_tol_px"),
            "jump_tol_relaxed": masks.get("jump_tol_relaxed", False),
        },
        "display": display,
        "consistency": {
            "mean": consistency_mean,
            "bad_pct": consistency_bad_pct,
            "hole_pct": float(hole.float().mean() * 100.0),
        },
    }
    if alpha is not None:
        meta["alpha_left"] = masks["left_aux"]
        meta["alpha_right"] = masks["right_aux"]
    return left, right, meta
