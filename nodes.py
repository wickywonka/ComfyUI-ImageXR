from __future__ import annotations

import os

import numpy as np
import torch
from PIL import Image
from comfy_api.latest import io, ui
import folder_paths
from comfy import model_management as mm

from .depth import create_estimator, fingerprint_model_files, list_model_files
from .stereo import synthesize_stereo, auto_convergence, auto_max_depth_m

LATEST_DIR = os.path.join("imagexr", "latest")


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
                tooltip="Depth model weight file in models/depth (Depth Pro 2 or MoGe). "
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
                "output node) to preview and enter WebXR on the headset."
            ),
            inputs=[
                io.Image.Input("image", tooltip="Source image; the first one of the batch is used."),
                *cls._model_combo(),
                io.Float.Input(
                    "strength", default=0.018, min=0.002, max=0.030, step=0.001,
                    tooltip="Max disparity as a fraction of image width. "
                            "0.007 weak / 0.010 mid / 0.018 strong.",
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
    def fingerprint_inputs(cls, image, model, strength):
        # The default signature only carries the model filename; track size/mtime
        # of the weight file (and the shared FOV checkpoint) so that replacing a
        # same-named file also invalidates the cache.
        return fingerprint_model_files(model)

    @classmethod
    def execute(cls, image, model, strength) -> io.NodeOutput:
        batch = image[:1]
        h, w = batch.shape[1], batch.shape[2]

        estimator = create_estimator(model)  # model = weight filename in models/depth
        rgb = batch[0].permute(2, 0, 1).float()  # (3, H, W) 0..1
        result = estimator.predict(rgb)  # focal length auto-estimated via FOV model
        focal = result.focallength_px  # None when the backend has no camera head
        max_depth_m = auto_max_depth_m(result.depth)
        convergence = auto_convergence(result.depth, max_depth_m)

        device = mm.get_torch_device()
        if device.type != "cpu":
            left, right = synthesize_stereo(
                rgb.to(device), result.depth.to(device), strength, convergence, max_depth_m,
            )
            left, right = left.cpu(), right.cpu()
        else:
            left, right = synthesize_stereo(
                rgb, result.depth, strength, convergence, max_depth_m,
            )
        stereo = torch.cat([left, right], dim=2)  # (3, H, 2W) 左右并排
        depth_img = _depth_preview(result.depth, max_depth_m)

        def _img(t: torch.Tensor) -> torch.Tensor:
            return t.permute(1, 2, 0).unsqueeze(0)  # (3,H,W) -> (1,H,W,3)

        focal_txt = f"f={focal:.0f}px" if focal else "f=—"
        status = f"{model} · {w}x{h} · {focal_txt} · strength {strength:.3f} · conv {convergence:.2f}(auto) · far {max_depth_m:.1f}m(auto)"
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
        divider = torch.zeros(3, h, div, device=st.device)
        stereo_preview = torch.cat([lb, divider, rb], dim=2)
        stereo_file = _save_png(stereo_preview, os.path.join(out_dir, "stereo.png"))

        status = f"{w}x{h} · VR pair in output/{LATEST_DIR}"
        return io.NodeOutput(ui={
            "left_file": [left_file],
            "right_file": [right_file],
            "stereo_file": [stereo_file],
            "status": [status],
        })
