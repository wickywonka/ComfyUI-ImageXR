from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from comfy_api.latest import io, ui
import folder_paths
from comfy import model_management as mm

from .depth import create_estimator, fingerprint_model_files, list_model_files
from .stereo import synthesize_stereo, auto_convergence, auto_max_depth_m

LATEST_DIR = os.path.join("imagexr", "latest")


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


def _depth_preview(depth: torch.Tensor, max_depth_m: float) -> torch.Tensor:
    """Grayscale (3, H, W) in [0, 1]: white = near, black = far/void."""
    d = depth.float()
    finite = d[torch.isfinite(d)]
    if finite.numel() == 0:
        return torch.zeros(3, *depth.shape)
    lo = max(float(finite.min()), 0.01)
    hi = min(float(finite.max()), max_depth_m)
    if hi - lo < 1e-6:
        hi = lo + 1e-6
    t = 1.0 - (d - lo) / (hi - lo)
    t = torch.where(torch.isfinite(t), t, torch.zeros_like(t)).clamp_(0.0, 1.0)
    return t.unsqueeze(0).expand(3, -1, -1).contiguous()


def _save_png(t: torch.Tensor, path: str) -> str:
    arr = (t.permute(1, 2, 0).cpu().numpy() * 255.0)
    arr = np.round(np.clip(arr, 0, 255)).astype(np.uint8)
    Image.fromarray(arr).save(path)
    return path


class ImageXR_MonoToStereo(io.ComfyNode):
    @staticmethod
    def _model_combo():
        files = list_model_files()
        return [
            io.Combo.Input(
                "model", options=files, default=files[0] if files else None,
                tooltip="Depth model weight file in models/depth (Depth Pro 2, MoGe, DA3 or PXDepth). "
                        "Only files actually present are listed; put new .pt files there "
                        "and restart ComfyUI.",
            )
        ]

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
                "Pass an RGBA image to keep transparency (the pair floats in passthrough mode). "
                "Pass a subject mask instead to keep the background and make the person more 3D."
            ),
            inputs=[
                io.Image.Input("image", tooltip="Source image; the first one of the batch is used. "
                                                "RGBA images are kept as-is; otherwise pass a mask input."),
                *cls._model_combo(),
                io.Float.Input(
                    "strength", default=0.018, min=0.002, max=0.030, step=0.001,
                    tooltip="Max disparity as a fraction of image width. "
                            "0.007 weak / 0.010 mid / 0.018 strong.",
                ),
                io.Boolean.Input(
                    "subject_enhance", default=True,
                    tooltip="主体增强：主体局部拉伸（近区域深度梯度铺满 + 增益曲线）与 "
                            "frontal 前额凸起（椭圆高斯 bump）。关闭后跳过这两个步骤。",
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
                    tooltip="主体区域掩码（白色 = 主体）。提供后主体拉伸/前额凸起/收敛平面估计"
                            "都只在主体区域内进行，让人物更立体；主体增强开关关闭时 mask 只影响收敛平面估计；"
                            "输出保持 RGB，背景保留。需要透明背景时直接传入 RGBA 图像。",
                ),
            ],
            outputs=[
                io.Image.Output(
                    "stereo",
                    tooltip="Side-by-side left/right pair. Connect to ImageXR VR Viewer.",
                ),
                io.Image.Output(
                    "depth",
                    tooltip="Optional. Metric depth preview: white near, black far.",
                ),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, image, model, strength, subject_enhance, pixels_mp, mask=None):
        # The default signature only carries the model filename; track size/mtime
        # of the weight file (and the shared FOV checkpoint) so that replacing a
        # same-named file also invalidates the cache. The pixel budget must be
        # part of the fingerprint or changing it leaves stale results.
        return [*fingerprint_model_files(model), pixels_mp, subject_enhance]

    @classmethod
    def execute(cls, image, model, strength, subject_enhance, pixels_mp, mask=None) -> io.NodeOutput:
        batch = image[:1]
        h, w = batch.shape[1], batch.shape[2]

        estimator = create_estimator(model)  # model = weight filename in models/depth
        rgb = batch[0][..., :3].permute(2, 0, 1).float()  # (3, H, W) 0..1
        image_alpha = batch[0][..., 3] if batch.shape[-1] == 4 else None  # RGBA source carries its own alpha

        # Pixel budget: downscale only the depth-estimation input, never the
        # parallax path. The restored depth is interpolated back to the source
        # resolution; the stereo synthesis keeps using the original rgb.
        work_size = _depth_work_size(h, w, pixels_mp)
        if work_size is not None:
            new_h, new_w = work_size
            work_rgb = F.interpolate(
                rgb.unsqueeze(0), size=(new_h, new_w), mode="bilinear", align_corners=False
            )[0]
        else:
            work_rgb = rgb
        result = estimator.predict(work_rgb)  # focal length auto-estimated via FOV model
        focal = result.focallength_px  # None when the backend has no camera head
        depth = result.depth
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
        max_depth_m = auto_max_depth_m(depth)

        # 主体掩码：显式 mask 或 RGBA 源的 Alpha 通道。深度统计、主体拉伸、前额凸起
        # 和收敛平面都以它为依据（人物本身的深度分布而非整图）。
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

        convergence = auto_convergence(depth, max_depth_m, fg=fg)

        device = mm.get_torch_device()
        if device.type != "cpu":
            left, right = synthesize_stereo(
                rgb.to(device), depth.to(device), strength, convergence, max_depth_m,
                fg=fg.to(device) if fg is not None else None,
                subject_enhance=subject_enhance,
            )
            left, right = left.cpu(), right.cpu()
        else:
            left, right = synthesize_stereo(
                rgb, depth, strength, convergence, max_depth_m, fg=fg,
                subject_enhance=subject_enhance,
            )
        if alpha_composite:
            alpha = fg_src.unsqueeze(0)  # (1, H, W)
            stereo = torch.cat([
                torch.cat([left, alpha], dim=0),
                torch.cat([right, alpha], dim=0),
            ], dim=2)  # (4, H, 2W): left/right side by side, RGBA instead of RGB
        else:
            stereo = torch.cat([left, right], dim=2)  # (3, H, 2W) 左右并排
        depth_img = _depth_preview(depth, max_depth_m)

        def _img(t: torch.Tensor) -> torch.Tensor:
            return t.permute(1, 2, 0).unsqueeze(0)  # (3,H,W) -> (1,H,W,3)

        focal_txt = f"f={focal:.0f}px" if focal else "f=—"
        status = f"{model} · {w}x{h} · {focal_txt} · strength {strength:.3f} · conv {convergence:.2f}(auto) · far {max_depth_m:.1f}m(auto)"
        if not subject_enhance:
            status += " · enhance:off"
        if alpha_composite:
            status += " · alpha"
        return io.NodeOutput(
            _img(stereo), _img(depth_img),
            ui=ui.PreviewText(status),
        )


class ImageXR_VR_Viewer(io.ComfyNode):
    """Required terminal/output node. Saves the stereo pair for the in-page
    WebXR viewer and feeds the frontend preview + Enter/Exit VR button."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImageXR_VR_Viewer",
            display_name="ImageXR VR Viewer",
            category="image/3d",
            search_aliases=["webxr", "vr", "viewer", "stereo preview", "headset"],
            is_output_node=True,
            description=(
                "Required output node for ImageXR. Previews the left/right stereo "
                "pair, saves it to output/imagexr/latest, and hosts the "
                "'Enter/Exit VR' button that opens the pair in the headset browser."
            ),
            inputs=[
                io.Image.Input("stereo", tooltip="Side-by-side stereo image from ImageXR Mono To Stereo."),
            ],
            outputs=[],
        )

    @classmethod
    def execute(cls, stereo) -> io.NodeOutput:
        st = stereo[:1][0].permute(2, 0, 1).float()  # (3, H, 2W)
        h, w2 = st.shape[1], st.shape[2]
        w = w2 // 2
        lb = st[:, :, :w]
        rb = st[:, :, w:w + w]

        out_dir = os.path.join(folder_paths.get_output_directory(), LATEST_DIR)
        os.makedirs(out_dir, exist_ok=True)
        left_file = _save_png(lb, os.path.join(out_dir, "left.png"))
        right_file = _save_png(rb, os.path.join(out_dir, "right.png"))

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
        return io.NodeOutput(ui={
            "left_file": [left_file],
            "right_file": [right_file],
            "stereo_file": [stereo_file],
            "status": [status],
        })
