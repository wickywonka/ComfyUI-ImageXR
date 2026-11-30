from __future__ import annotations

import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from comfy_api.latest import io, ui
import folder_paths
from comfy import model_management as mm

from .depth import create_estimator, fingerprint_model_files, list_model_files
from .stereo import synthesize_stereo, auto_max_depth_m, _safe_quantile

LATEST_DIR = os.path.join("imagexr", "latest")

# Custom socket type carrying the metric depth payload between the two halves
# of the pipeline: the depth estimation node and the parallax synthesis node.
# Lets strength / depth_processing / range_expand be re-run without re-invoking
# the depth model.
DepthSocket = io.Custom("IMAGEXR_DEPTH")

# Display contract from the stereo nodes to the VR viewer: the plane distance,
# the focal used for synthesis, and the source size. The viewer sizes the
# plane as W*D/f, H*D/f so the baked parallax decodes at the intended scale.
GeometrySocket = io.Custom("IMAGEXR_GEOMETRY")


def _depth_work_size(h: int, w: int, pixels_mp: float) -> tuple[int, int] | None:
    """Downscale target (H, W) to at most `pixels_mp` million pixels, keeping
    aspect ratio, rounded down to a multiple of 14 (the PXDepth patch size;
    harmless for other models). Returns None when the downscale would not be
    meaningful (image already within budget or too small)."""
    area = pixels_mp * 1e6
    if h <= 0 or w <= 0 or area <= 0 or h * w <= area:
        return None
    aspect = w / h
    new_w = max(14, (int(round((area * aspect) ** 0.5)) // 14) * 14)
    new_h = max(14, (int(round(new_w / aspect)) // 14) * 14)
    if new_h * new_w >= h * w:
        return None
    return new_h, new_w


_JET_POS = (0.0, 0.125, 0.375, 0.625, 0.875, 1.0)
_JET_COLORS = (
    (0.0, 0.0, 0.5),   # dark blue
    (0.0, 0.0, 1.0),   # blue
    (0.0, 1.0, 1.0),   # cyan
    (1.0, 1.0, 0.0),   # yellow
    (1.0, 0.0, 0.0),   # red
    (0.5, 0.0, 0.0),   # dark red
)


def _jet(t: torch.Tensor) -> torch.Tensor:
    """Classic jet colormap, piecewise-linear over the standard stops.

    t in [0, 1]: 0 = far (dark blue), 1 = near (dark red). Returns (H, W, 3).
    """
    t = t.clamp(0.0, 1.0)
    pos = torch.tensor(_JET_POS, device=t.device)
    cols = torch.tensor(_JET_COLORS, device=t.device)
    idx = ((t.unsqueeze(-1) >= pos).sum(-1) - 1).clamp(0, 4)
    frac = (t - pos[idx]) / (pos[idx + 1] - pos[idx])
    out = torch.zeros(*t.shape, 3, device=t.device)
    for c in range(3):
        out[..., c] = torch.lerp(cols[idx, c], cols[idx + 1, c], frac)
    return out


def _depth_preview(depth: torch.Tensor) -> torch.Tensor:
    """Color preview (3, H, W) in [0, 1]: hot colors = near, cool = far, black = invalid.

    Display range is the 0.5%-99.5% percentile band of finite depth, wider
    than the old min..99th-percentile clamp, so the far/sky region keeps its
    gradation instead of saturating. Non-finite (invalid) pixels stay black.
    """
    d = depth.float()
    finite = d[torch.isfinite(d)]
    if finite.numel() == 0:
        return torch.zeros(3, *depth.shape)
    lo, hi = _safe_quantile(finite, torch.tensor([0.005, 0.995], device=d.device))
    if hi - lo < 1e-6:
        hi = lo + 1e-6
    t = 1.0 - (d - lo) / (hi - lo)
    t = torch.where(torch.isfinite(t), t, torch.zeros_like(t)).clamp_(0.0, 1.0)
    rgb = _jet(t)
    invalid = ~torch.isfinite(d)
    rgb = torch.where(invalid.unsqueeze(-1), torch.zeros_like(rgb), rgb)
    return rgb.permute(2, 0, 1).contiguous()


def _processed_depth_preview(depth: torch.Tensor, invalid: torch.Tensor) -> torch.Tensor:
    """Color preview of the final processed depth (what the warp actually uses).

    The final depth is not pinned in [0, 1] (range expansion can push values
    below 0 / above 1), so display uses the 0.5%-99.5% finite percentile band
    with hot = near / cool = far — the same display mapping as the raw metric
    preview, rendered on the processed depth. `invalid` marks pixels invalid
    in the raw metric depth; those pixels are colored black.
    """
    d = depth.float()
    valid = ~invalid.to(d.device).bool()
    vals = d[valid]
    if vals.numel() == 0:
        return torch.zeros(3, *d.shape)
    lo, hi = _safe_quantile(vals, torch.tensor([0.005, 0.995], device=d.device))
    if hi - lo < 1e-6:
        hi = lo + 1e-6
    t = (d - lo) / (hi - lo)
    t = torch.where(valid, t, torch.zeros_like(t)).clamp_(0.0, 1.0)
    rgb = _jet(t)
    rgb = torch.where((~valid).unsqueeze(-1), torch.zeros_like(rgb), rgb)
    return rgb.permute(2, 0, 1).contiguous()


def _normal_preview(normal: torch.Tensor | None, h: int, w: int) -> torch.Tensor:
    """Normal map preview (3, H, W) in [0, 1]: RGB = n*0.5+0.5, front-facing = blue.
    Black when the backend provides no normals."""
    if normal is None:
        return torch.zeros(3, h, w)
    return (normal.permute(2, 0, 1) * 0.5 + 0.5).clamp(0.0, 1.0)


def _save_png(t: torch.Tensor, path: str) -> str:
    arr = (t.permute(1, 2, 0).cpu().numpy() * 255.0)
    arr = np.round(np.clip(arr, 0, 255)).astype(np.uint8)
    Image.fromarray(arr).save(path)
    return path


def _img(t: torch.Tensor) -> torch.Tensor:
    return t.permute(1, 2, 0).unsqueeze(0)  # (C,H,W) -> (1,H,W,C)


def _model_combo():
    files = list_model_files()
    return [
        io.Combo.Input(
            "model", options=files,
            tooltip="Depth model weight file in models/depth (Depth Pro 2, MoGe, DA3 or PXDepth). "
                    "Only files actually present are listed; put new .pt files there "
                    "and restart ComfyUI.",
        )
    ]


def _estimate_depth_impl(rgb, model, pixels_mp):
    """Estimate metric depth for one (3, H, W) CPU image.

    Returns (depth (H, W) float32 CPU with inf for invalid pixels, focal_px | None,
    normal (H, W, 3) or None). The image is downscaled to the pixel budget only for
    the depth-estimation stage; the returned depth is restored to the source
    resolution so the parallax stage keeps the original image.
    """
    h, w = rgb.shape[1], rgb.shape[2]
    work_size = _depth_work_size(h, w, pixels_mp)
    if work_size is not None:
        new_h, new_w = work_size
        work_rgb = F.interpolate(
            rgb.unsqueeze(0), size=(new_h, new_w), mode="bilinear",
            align_corners=False, antialias=True,
        )[0]
    else:
        work_rgb = rgb
    result = create_estimator(model).predict(work_rgb)
    depth = result.depth
    focal = result.focallength_px
    if focal is not None and work_size is not None:
        # The estimator reports focal for the downscaled input; scale it to the
        # source resolution so the pixel disparity stays resolution-correct.
        focal = focal * (w / float(work_size[1]))
    if (depth.shape[-2], depth.shape[-1]) != (h, w):
        # Restore to the original resolution, preserving non-finite (invalid)
        # pixels as inf instead of letting inf blend into neighbouring pixels.
        fin = torch.isfinite(depth)
        safe = torch.where(fin, depth, torch.zeros_like(depth))
        depth = F.interpolate(
            safe.unsqueeze(0).unsqueeze(0), size=(h, w),
            mode="bilinear", align_corners=False,
        )[0, 0]
        fin_up = F.interpolate(
            fin.float().unsqueeze(0).unsqueeze(0), size=(h, w), mode="nearest"
        )[0, 0]
        depth = torch.where(fin_up > 0.5, depth, torch.tensor(float("inf")))
    normal = result.normal
    if normal is not None and normal.shape[-2:] != (h, w):
        # 降分辨率估计:恢复 normal 到源分辨率（镜像插值），保持每个像素方向信息。
        normal = F.interpolate(
            normal.permute(2, 0, 1).unsqueeze(0),
            size=(h, w), mode="bilinear", align_corners=False,
        )[0].permute(1, 2, 0)
        # 双线性插值会混合相邻方向、损失单位长度，重新归一化。
        normal = normal / normal.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return depth, focal, normal


def _parallax_note(meta):
    """Compact parallax-mode note for the status line."""
    p = meta.get("parallax")
    if not p:
        return ""
    mode = p["mode"]
    if mode == "metric":
        note = f" · metric {p['baseline_mm']:.1f}mm f={p['focal_px']:.0f}px"
    elif mode == "virtual_metric":
        note = (f" · virtual {p['baseline_mm']:.1f}mm "
                f"{p['virtual_near_m']:.1f}-{p['virtual_far_m']:.1f}m")
    elif p["baseline_mm"] > 0:
        note = " · relative (no focal)"
    else:
        return ""
    disp = meta.get("display")
    if disp:
        note += f" · plane {disp['distance_m']:.2f}m"
    if p.get("range_expand_skipped"):
        note += " · range-expand skipped"
    return note


def _status_extra(meta):
    """Compact consistency/hole note for the status line and the optional mask."""
    c = meta.get("consistency")
    if not c:
        return ""
    note = f" · align {c['mean']:.2f}/{c['bad_pct']:.1f}%"
    if c["hole_pct"] > 1.0:
        note += f" · hole {c['hole_pct']:.1f}%"
    return note


def _disocclusion_mask(meta):
    """(1, H, W) float mask: 1.0 = exposed region behind the silhouette."""
    hole = meta.get("disocclusion")
    if hole is None:
        return None
    return hole.float().unsqueeze(0)


def _synthesize_stereo(image, depth, mask, strength, normal=None,
                     depth_processing=True, range_expand=True,
                     focal_px=None, baseline_mm=0.0,
                     screen_distance_m=0.0, virtual_near_m=0.3, virtual_far_m=10.0):
    """Synthesize the side-by-side stereo pair from a metric depth map.

    image: (B, H, W, C) tensor (RGBA sources keep their alpha).
    depth: (H, W) float32 CPU tensor (inf for invalid pixels).
    focal_px / baseline_mm: calibrated parallax (0 baseline = strength-based).
    screen_distance_m / virtual_near_m / virtual_far_m: display-contract inputs.
    Returns (stereo (C, H, 2W) CPU tensor, meta dict with convergence/max_depth_m,
    the per-eye valid/disocclusion masks, consistency stats, the display contract
    and the alpha_composite flag).
    """
    batch = image[:1]
    h, w = batch.shape[1], batch.shape[2]
    rgb = batch[0][..., :3].permute(2, 0, 1).float()
    image_alpha = batch[0][..., 3] if batch.shape[-1] == 4 else None

    max_depth_m = auto_max_depth_m(depth)

    # 主体掩码：显式 mask 或 RGBA 源的 Alpha 通道。主体拉伸、前额凸起和收敛平面
    # 都以它为依据（人物本身的深度分布而非整图）。
    # 注意：显式 mask 只聚焦深度统计，不产出透明通道 —— 背景保留；
    # 只有 RGBA 源图会把 Alpha 带入输出（透明背景 / 透视模式）。
    fg_src = None
    alpha_composite = False
    if mask is not None:
        fg_src = mask[0] if mask.dim() == 3 else mask[0, ..., 0]
        fg_src = fg_src.float().clamp(0.0, 1.0).cpu()
        if fg_src.shape[-2:] != (h, w):
            fg_src = F.interpolate(
                fg_src.unsqueeze(0).unsqueeze(0), size=(h, w),
                mode="bilinear", align_corners=False,
            )[0, 0]
    elif image_alpha is not None:
        fg_src = image_alpha.float().clamp(0.0, 1.0).cpu()
        alpha_composite = True
    fg = (fg_src > 0.5) if fg_src is not None else None
    if fg is not None and fg.sum().item() < 100:
        fg = None  # 主体区域太碎，回退全图统计

    device = mm.get_torch_device()
    if device.type != "cpu":
        left, right, meta = synthesize_stereo(
            rgb.to(device), depth.to(device), strength, None, max_depth_m,
            fg=fg.to(device) if fg is not None else None,
            normal=normal.to(device) if normal is not None else None,
            depth_processing=depth_processing,
            range_expand=range_expand,
            focal_px=focal_px,
            baseline_mm=baseline_mm,
            alpha=image_alpha if alpha_composite else None,
            screen_distance_m=screen_distance_m,
            virtual_near_m=virtual_near_m,
            virtual_far_m=virtual_far_m,
        )
        left, right = left.cpu(), right.cpu()
    else:
        left, right, meta = synthesize_stereo(
            rgb, depth, strength, None, max_depth_m, fg=fg,
            normal=normal,
            depth_processing=depth_processing,
            range_expand=range_expand,
            focal_px=focal_px,
            baseline_mm=baseline_mm,
            alpha=image_alpha if alpha_composite else None,
            screen_distance_m=screen_distance_m,
            virtual_near_m=virtual_near_m,
            virtual_far_m=virtual_far_m,
        )
    if alpha_composite:
        alpha_l = meta["alpha_left"].unsqueeze(0).cpu()
        alpha_r = meta["alpha_right"].unsqueeze(0).cpu()
        stereo = torch.cat([
            torch.cat([left, alpha_l], dim=0),
            torch.cat([right, alpha_r], dim=0),
        ], dim=2)  # (4, H, 2W): each eye's alpha follows its own parallax
    else:
        stereo = torch.cat([left, right], dim=2)  # (3, H, 2W) 左右并排
    meta["alpha_composite"] = alpha_composite
    return stereo, meta


class ImageXR_MonoToDepth(io.ComfyNode):
    """Metric depth estimation — the expensive stage. Only the depth estimator
    is invoked here; the parallax synthesis lives in ImageXR Depth To Stereo."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImageXR_MonoToDepth",
            display_name="ImageXR Mono To Depth",
            category="image/3d",
            search_aliases=["depth", "mono depth", "imagexr"],
            description=(
                "Estimates metric depth from a single image (Depth Pro 2 / MoGe / "
                "DA3 / PXDepth). Connect the depth output to ImageXR Depth To Stereo "
                "for the stereo synthesis — the model is only invoked here, so "
                "changing parallax parameters downstream does not re-run it."
            ),
            inputs=[
                io.Image.Input("image", tooltip="Source image; the first one of the batch is used. "
                                                "Only the RGB content is used."),
                *_model_combo(),
                io.Float.Input(
                    "pixels_mp", default=2.0, min=0.0, max=64.0, step=0.5,
                    tooltip="Working resolution budget for the depth estimation stage, in millions of pixels "
                            "(e.g. 1.5 = 1.5 MP). The image is downscaled to this area and only the depth is taken from "
                            "the downscaled image; stereo parallax still uses the original resolution. 0 = native "
                            "resolution (unchanged behavior).",
                ),
            ],
            outputs=[
                DepthSocket.Output(
                    "depth",
                    tooltip="Metric depth payload (H, W) float32, inf for invalid pixels. "
                            "Feed into ImageXR Depth To Stereo.",
                ),
                io.Image.Output(
                    "depth_preview",
                    display_name="Depth Preview",
                    tooltip="Color preview: hot = near, cool = far, black = invalid.",
                ),
                DepthSocket.Output(
                    "depth_normal",
                    display_name="Depth Normal",
                    tooltip="Per-pixel unit normal (H, W, 3) for MoGe models (ignored for other "
                            "backends). Connect it to ImageXR Depth To Stereo's depth_normal input to "
                            "use it when present.",
                ),
                io.Image.Output(
                    "normal_preview",
                    display_name="Normal Preview",
                    tooltip="Normal map preview (RGB = normal*0.5+0.5): front-facing = blue. "
                            "Black when the backend has no normals.",
                ),
                io.Float.Output(
                    "focal_px",
                    display_name="Focal (px)",
                    tooltip="Focal length in source-image pixels, or 0 when the backend "
                            "has no camera head. Connect to ImageXR Depth To Stereo to "
                            "enable metric parallax (with a baseline).",
                ),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, image, model, pixels_mp):
        # The default signature only carries the model filename; track size/mtime
        # of the weight file (and the shared FOV checkpoint) so that replacing a
        # same-named file also invalidates the cache. The pixel budget must be
        # part of the fingerprint or changing it leaves stale results.
        return [*fingerprint_model_files(model), pixels_mp]

    @classmethod
    def execute(cls, image, model, pixels_mp) -> io.NodeOutput:
        batch = image[:1]
        h, w = batch.shape[1], batch.shape[2]
        rgb = batch[0][..., :3].permute(2, 0, 1).float()
        depth, focal, normal = _estimate_depth_impl(rgb, model, pixels_mp)
        depth_img = _depth_preview(depth)
        focal_txt = f"f={focal:.0f}px" if focal else "f=—"
        status = f"{model} · {w}x{h} · {focal_txt}"
        if normal is not None:
            status += " · normal"
        normal_img = _normal_preview(normal, h, w)
        return io.NodeOutput(
            depth, _img(depth_img), normal, _img(normal_img),
            float(focal) if focal else 0.0,
            ui=ui.PreviewText(status),
        )


class ImageXR_DepthToStereo(io.ComfyNode):
    """Parallax synthesis — cheap stage. Re-runs on every strength/mask
    change without touching the depth estimator."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImageXR_DepthToStereo",
            display_name="ImageXR Depth To Stereo",
            category="image/3d",
            search_aliases=["stereo", "parallax", "webxr", "imagexr"],
            description=(
                "Synthesizes the rectified left/right pair from a metric depth map "
                "estimated by ImageXR Mono To Depth. Changing strength / "
                "mask here does NOT re-run the depth model. "
                "Connect stereo to the ImageXR VR Viewer (the required output "
                "node) to preview and enter WebXR on the headset. Pass an RGBA "
                "image to keep transparency (the alpha is warped alongside the "
                "RGB and the pair floats in passthrough mode); pass a subject mask "
                "instead to keep the background and "
                "make the person more 3D."
            ),
            inputs=[
                io.Image.Input("image", tooltip="Source image; the first one of the batch is used. "
                                                "RGBA images are kept as-is; otherwise pass a mask input."),
                DepthSocket.Input("depth", tooltip="Metric depth payload from ImageXR Mono To Depth."),
                DepthSocket.Input("depth_normal", optional=True,
                                  display_name="Normal",
                                  tooltip="Unit normal payload from ImageXR Mono To Depth (MoGe only)."),
                io.Float.Input(
                    "strength", default=0.006, min=0.002, max=0.030, step=0.001,
                    tooltip="Nominal disparity scale as a fraction of the shorter image "
                            "dimension. Range expansion amplifies the near side, so the "
                            "effective peak can exceed it. 0.004 weak / 0.006 mid / 0.009 strong.",
                ),
                io.Combo.Input(
                    "depth_processing", options=["on", "off"], default="off",
                    display_name="Depth Processing",
                    tooltip="Enable/disable the bilateral + edge-adaptive-blur preparation chain "
                            "(default off: percentile normalization plus normal fusion).",
                ),
                io.Combo.Input(
                    "range_expand", options=["on", "off"], default="on",
                    display_name="Range Expand",
                    tooltip="Skip/enable the range-expansion + center-bias + push-back preparation (it "
                            "amplifies the near side, compresses the far disparity, then pushes the whole "
                            "scene back). Default on. Ignored whenever stereo_baseline_mm > 0: both "
                            "calibrated routes need an untouched depth axis.",
                ),
                io.Mask.Input(
                    "mask", optional=True,
                    tooltip="Subject mask (white = subject). When provided, the "
                            "convergence-plane estimation runs only on the subject region; "
                            "the output stays RGB with the background kept. For transparency, pass an "
                            "RGBA image directly.",
                ),
                io.Float.Input(
                    "focal_px", default=0.0, min=0.0, max=200000.0, step=1.0,
                    display_name="Focal (px)",
                    tooltip="Focal length in source-image pixels from ImageXR Mono To Depth. "
                            "0 = unknown; leave unconnected for strength-based parallax.",
                ),
                io.Float.Input(
                    "stereo_baseline_mm", default=0.0, min=0.0, max=120.0, step=0.5,
                    display_name="Stereo Baseline (mm)",
                    tooltip="Physical interocular distance for calibrated parallax: 0 = off "
                            "(strength-based). When > 0, the per-eye shift follows f*B/z: "
                            "the focal comes from Mono To Depth, or a viewer-matched virtual "
                            "focal is used when the backend has none. strength and range "
                            "expansion are ignored.",
                ),
                io.Float.Input(
                    "screen_distance_m", default=0.0, min=0.0, max=20.0, step=0.1,
                    display_name="Screen Distance (m)",
                    tooltip="Plane placement for the calibrated routes. 0 = auto: with a focal "
                            "length the subject plane is clamped to 0.5-4 m; without one it "
                            "stays at 1 m. The pair is synthesized for this distance; the VR "
                            "viewer applies it from the geometry output.",
                ),
                io.Float.Input(
                    "virtual_near_m", default=0.3, min=0.05, max=20.0, step=0.05,
                    display_name="Virtual Near (m)",
                    tooltip="No-focal route only: nearest virtual depth. Ignored when the "
                            "backend reports a focal length.",
                ),
                io.Float.Input(
                    "virtual_far_m", default=10.0, min=0.5, max=100.0, step=0.5,
                    display_name="Virtual Far (m)",
                    tooltip="No-focal route only: farthest virtual depth. Ignored when the "
                            "backend reports a focal length.",
                ),
            ],
            outputs=[
                io.Image.Output(
                    "stereo",
                    tooltip="Side-by-side left/right pair. Connect to ImageXR VR Viewer.",
                ),
                io.Mask.Output(
                    "disocclusion_mask",
                    tooltip="Exposed band behind the silhouette: 1.0 = no valid source found. "
                            "The stereo images fill this band from the bordering background; "
                            "the mask still reports where the band is.",
                ),
                io.Image.Output(
                    "depth_preview",
                    display_name="Final Depth Preview",
                    tooltip="Color preview of the final processed depth (post normalization, "
                            "optional range expansion and smoothing, what the warp actually uses): "
                            "hot = near, cool = far, black = invalid.",
                ),
                GeometrySocket.Output(
                    "geometry",
                    display_name="Geometry",
                    tooltip="Display contract (plane distance, focal, source size) for "
                            "ImageXR VR Viewer. Connect it so the viewer sizes and places "
                            "the plane exactly.",
                ),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, image, depth, depth_normal=None, mask=None, strength=0.006, depth_processing="off", range_expand="on", focal_px=0.0, stereo_baseline_mm=0.0, screen_distance_m=0.0, virtual_near_m=0.3, virtual_far_m=10.0):
        # Connected inputs (image/depth/depth_normal/mask) are skipped by the
        # framework; only the widgets that change the render need to be
        # fingerprinted. focal_px may be a link (skipped) or a literal widget.
        return [strength, depth_processing, range_expand, stereo_baseline_mm, focal_px,
                screen_distance_m, virtual_near_m, virtual_far_m]

    @classmethod
    def execute(cls, image, depth, depth_normal=None, mask=None, strength=0.006, depth_processing="off", range_expand="on", focal_px=0.0, stereo_baseline_mm=0.0, screen_distance_m=0.0, virtual_near_m=0.3, virtual_far_m=10.0) -> io.NodeOutput:
        stereo, meta = _synthesize_stereo(image, depth, mask, strength,
                                         normal=depth_normal,
                                         depth_processing=(depth_processing != "off"),
                                         range_expand=(range_expand != "off"),
                                         focal_px=focal_px or None,
                                         baseline_mm=stereo_baseline_mm,
                                         screen_distance_m=screen_distance_m,
                                         virtual_near_m=virtual_near_m,
                                         virtual_far_m=virtual_far_m)
        status = f"strength {strength:.3f} · conv {meta['convergence']:.2f}(auto) · far {meta['max_depth_m']:.1f}m(auto)"
        if meta["alpha_composite"]:
            status += " · alpha"
        mask_out = _disocclusion_mask(meta)
        invalid = ~torch.isfinite(depth)
        depth_preview = _processed_depth_preview(meta["final_depth"], invalid).cpu()
        return io.NodeOutput(
            _img(stereo), mask_out, _img(depth_preview), meta.get("display"),
            ui=ui.PreviewText(status + _parallax_note(meta) + _status_extra(meta)),
        )


class ImageXR_MonoToStereo(io.ComfyNode):
    """Convenience wrapper: depth estimation + parallax synthesis in one node.

    Kept for backward compatibility. For a workflow where strength /
    mask changes shouldn't re-run the depth model, use
    ImageXR Mono To Depth + ImageXR Depth To Stereo instead.
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImageXR_MonoToStereo",
            display_name="ImageXR Mono To Stereo",
            category="image/3d",
            search_aliases=["stereo", "webxr", "vr", "depth", "3d photo", "mono to stereo"],
            description=(
                "Estimates metric depth from a single image and synthesizes a "
                "rectified left/right stereo pair (returned as a side-by-side "
                "image). Connect stereo to the ImageXR VR Viewer (the required "
                "output node) to preview and enter WebXR on the headset. "
                "Pass an RGBA image to keep transparency; the alpha follows the "
                "parallax, so the pair floats in passthrough mode. "
                "Pass a subject mask instead to keep the background and make the person more 3D. "
                "For cheaper iteration, use ImageXR Mono To Depth + ImageXR Depth To Stereo."
            ),
            inputs=[
                io.Image.Input("image", tooltip="Source image; the first one of the batch is used. "
                                                "RGBA images are kept as-is; otherwise pass a mask input."),
                *_model_combo(),
                io.Float.Input(
                    "strength", default=0.006, min=0.002, max=0.030, step=0.001,
                    tooltip="Nominal disparity scale as a fraction of the shorter image "
                            "dimension. Range expansion amplifies the near side, so the "
                            "effective peak can exceed it. 0.004 weak / 0.006 mid / 0.009 strong.",
                ),
                io.Combo.Input(
                    "depth_processing", options=["on", "off"], default="off",
                    display_name="Depth Processing",
                    tooltip="Enable/disable the bilateral + edge-adaptive-blur preparation chain "
                            "(default off: percentile normalization plus normal fusion).",
                ),
                io.Combo.Input(
                    "range_expand", options=["on", "off"], default="on",
                    display_name="Range Expand",
                    tooltip="Skip/enable the range-expansion + center-bias + push-back preparation (it "
                            "amplifies the near side, compresses the far disparity, then pushes the whole "
                            "scene back). Default on. Ignored whenever stereo_baseline_mm > 0: both "
                            "calibrated routes need an untouched depth axis.",
                ),
                io.Float.Input(
                    "pixels_mp", default=2.0, min=0.0, max=64.0, step=0.5,
                    tooltip="Working resolution budget for the depth estimation stage, in millions of pixels "
                            "(e.g. 1.5 = 1.5 MP). The image is downscaled to this area and only the depth is taken from "
                            "the downscaled image; stereo parallax still uses the original resolution. 0 = native "
                            "resolution (unchanged behavior).",
                ),
                io.Mask.Input(
                    "mask", optional=True,
                    tooltip="Subject mask (white = subject). When provided, the "
                            "convergence-plane estimation runs only on the subject region; "
                            "the output stays RGB with the background kept. For transparency, pass an "
                            "RGBA image directly.",
                ),
                io.Float.Input(
                    "stereo_baseline_mm", default=0.0, min=0.0, max=120.0, step=0.5,
                    display_name="Stereo Baseline (mm)",
                    tooltip="Physical interocular distance for calibrated parallax: 0 = off "
                            "(strength-based). When > 0, the per-eye shift follows f*B/z: "
                            "the focal comes from the depth backend, or a viewer-matched "
                            "virtual focal is used when it has none. strength and range "
                            "expansion are ignored.",
                ),
                io.Float.Input(
                    "screen_distance_m", default=0.0, min=0.0, max=20.0, step=0.1,
                    display_name="Screen Distance (m)",
                    tooltip="Plane placement for the calibrated routes. 0 = auto: with a focal "
                            "length the subject plane is clamped to 0.5-4 m; without one it "
                            "stays at 1 m. The pair is synthesized for this distance; the VR "
                            "viewer applies it from the geometry output.",
                ),
                io.Float.Input(
                    "virtual_near_m", default=0.3, min=0.05, max=20.0, step=0.05,
                    display_name="Virtual Near (m)",
                    tooltip="No-focal route only: nearest virtual depth. Ignored when the "
                            "backend reports a focal length.",
                ),
                io.Float.Input(
                    "virtual_far_m", default=10.0, min=0.5, max=100.0, step=0.5,
                    display_name="Virtual Far (m)",
                    tooltip="No-focal route only: farthest virtual depth. Ignored when the "
                            "backend reports a focal length.",
                ),
            ],
            outputs=[
                io.Image.Output(
                    "stereo",
                    tooltip="Side-by-side left/right pair. Connect to ImageXR VR Viewer.",
                ),
                io.Image.Output(
                    "depth",
                    tooltip="Optional. Color depth preview: hot = near, cool = far, black = invalid.",
                ),
                GeometrySocket.Output(
                    "geometry",
                    display_name="Geometry",
                    tooltip="Display contract (plane distance, focal, source size) for "
                            "ImageXR VR Viewer.",
                ),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, image, model, strength, pixels_mp, mask=None, depth_processing="off", range_expand="on", stereo_baseline_mm=0.0, screen_distance_m=0.0, virtual_near_m=0.3, virtual_far_m=10.0):
        # The default signature only carries the model filename; track size/mtime
        # of the weight file (and the shared FOV checkpoint) so that replacing a
        # same-named file also invalidates the cache. The pixel budget must be
        # part of the fingerprint or changing it leaves stale results.
        return [*fingerprint_model_files(model), pixels_mp, depth_processing, range_expand,
                stereo_baseline_mm, screen_distance_m, virtual_near_m, virtual_far_m]

    @classmethod
    def execute(cls, image, model, strength, pixels_mp, mask=None, depth_processing="off", range_expand="on", stereo_baseline_mm=0.0, screen_distance_m=0.0, virtual_near_m=0.3, virtual_far_m=10.0) -> io.NodeOutput:
        batch = image[:1]
        h, w = batch.shape[1], batch.shape[2]
        rgb = batch[0][..., :3].permute(2, 0, 1).float()
        depth, focal, normal = _estimate_depth_impl(rgb, model, pixels_mp)
        stereo, meta = _synthesize_stereo(batch, depth, mask, strength,
                                         normal=normal,
                                         depth_processing=(depth_processing != "off"),
                                         range_expand=(range_expand != "off"),
                                         focal_px=focal,
                                         baseline_mm=stereo_baseline_mm,
                                         screen_distance_m=screen_distance_m,
                                         virtual_near_m=virtual_near_m,
                                         virtual_far_m=virtual_far_m)
        depth_img = _depth_preview(depth)

        focal_txt = f"f={focal:.0f}px" if focal else "f=—"
        status = f"{model} · {w}x{h} · {focal_txt} · strength {strength:.3f} · conv {meta['convergence']:.2f}(auto) · far {meta['max_depth_m']:.1f}m(auto)"
        if meta["alpha_composite"]:
            status += " · alpha"
        return io.NodeOutput(
            _img(stereo), _img(depth_img), meta.get("display"),
            ui=ui.PreviewText(status + _parallax_note(meta) + _status_extra(meta)),
        )


class ImageXR_VR_Viewer(io.ComfyNode):
    """Required terminal/output node. Saves the stereo pair for the in-page
    WebXR viewer and feeds the frontend preview + Web XR button."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImageXR_VR_Viewer",
            display_name="ImageXR VR Viewer",
            category="image/3d",
            search_aliases=["webxr", "viewer", "stereo preview", "headset"],
            is_output_node=True,
            description=(
                "Required output node for ImageXR. Previews the left/right stereo "
                "pair, saves it to output/imagexr/latest, and hosts the "
                "'Web XR' button that opens the pair in the headset browser."
            ),
            inputs=[
                io.Image.Input("stereo", tooltip="Side-by-side stereo image from ImageXR Mono To Stereo."),
                GeometrySocket.Input(
                    "geometry", optional=True,
                    display_name="Geometry",
                    tooltip="Display contract from ImageXR Depth To Stereo / Mono To Stereo. "
                            "When connected it is saved to geometry.json so the WebXR viewer "
                            "sizes and places the plane exactly.",
                ),
            ],
            outputs=[],
        )

    @classmethod
    def execute(cls, stereo, geometry=None) -> io.NodeOutput:
        st = stereo[:1][0].permute(2, 0, 1).float()  # (3, H, 2W)
        h, w2 = st.shape[1], st.shape[2]
        w = w2 // 2
        lb = st[:, :, :w]
        rb = st[:, :, w:w + w]

        out_dir = os.path.join(folder_paths.get_output_directory(), LATEST_DIR)
        os.makedirs(out_dir, exist_ok=True)
        left_file = _save_png(lb, os.path.join(out_dir, "left.png"))
        right_file = _save_png(rb, os.path.join(out_dir, "right.png"))

        # Display contract: the WebXR viewer reads this next to the eye images.
        # A run without geometry removes a stale file so an old contract is
        # never applied to a new pair.
        geom_path = os.path.join(out_dir, "geometry.json")
        if geometry is None:
            if os.path.exists(geom_path):
                try:
                    os.remove(geom_path)
                except OSError:
                    pass
        else:
            with open(geom_path, "w", encoding="utf-8") as f:
                json.dump(geometry, f, indent=2)

        # 平板预览：在汇合缝隙处加一条黑色分隔线，把硬切变成刻意的分界
        # (VR 配对图 left/right.png 保留原始无缝内容)
        div = max(4, w // 500)
        n_ch = st.shape[0]
        divider = torch.zeros(n_ch, h, div, device=st.device)
        if n_ch == 4:
            divider[3] = 1.0
        stereo_preview = torch.cat([lb, divider, rb], dim=2)
        stereo_file = _save_png(stereo_preview, os.path.join(out_dir, "stereo.png"))

        status = f"{w}x{h} · VR pair in output/{LATEST_DIR}"
        if geometry:
            status += f" · plane {geometry.get('distance_m', 0.0):.2f}m"
        return io.NodeOutput(ui={
            "left_file": [left_file],
            "right_file": [right_file],
            "stereo_file": [stereo_file],
            "status": [status],
        })
