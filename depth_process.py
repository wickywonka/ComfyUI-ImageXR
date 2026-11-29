"""独立的深度处理逻辑：归一化、整体拉伸、人体增强、局部/前额凸起、RGB 引导 bilateral 和平滑。

该模块负责把 metric depth 变成 warp 可消费的平滑深度。使用时调用
`prepare_depth(...)` 后，再与 `depth_refine.apply_normal_edge` 合并。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def prepare_depth(
    z: torch.Tensor,
    image: torch.Tensor,
    fg: torch.Tensor | None,
    subject_enhance: str,
    depth_curve: str = "log",
):
    """归一化 + 整体拉伸 + 人体增强 + bilateral + 边缘平滑。

    返回 (d, edge_map)：d 为平滑后的深度，edge_map 为 warp 前的边缘抑制图。
    """
    try:
        from . import stereo as _S
    except ImportError:
        import stereo as _S

    preset = _S.subject_enhance_preset(subject_enhance)[1]
    d = _S._percentile_depth(z, depth_curve)
    d = _S._overall_stretch(d)
    if preset is not None:
        d = _S._local_subject_stretch(
            d,
            fg=fg,
            out_lo=preset["stretch_out_lo"], out_hi=preset["stretch_out_hi"],
            gain=preset["stretch_gain"],
        )
        d = _S._frontal_bump(d, fg=fg, amp=preset["bump_amp"], lo_ref=preset["bump_lo_ref"])

    d = _S._asym_bilateral(d, image, fg=fg)
    edge_map0 = _S._edge_suppress(d)
    d = _S._adaptive_blur(d, edge_map0)
    edge_map = _S._edge_suppress(d)
    return d, edge_map
