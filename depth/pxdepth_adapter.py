from __future__ import annotations

import importlib.util
import logging
import os
import re
from typing import Optional

import torch
import torch.nn.functional as F
import folder_paths
from comfy import model_management as mm

from .base import DepthEstimator, DepthResult, release_to_cpu

# Registered in ComfyUI model folder ``models/depth``.
DEPTH_FOLDER = "depth"

_PXDEPTH_FILE_RE = re.compile(r"pxdepth-.*\.pt$")

_ESTIMATORS: dict[str, "PXDepthEstimator"] = {}


def _pxdepth_available() -> bool:
    return importlib.util.find_spec("pxdepth") is not None


def list_model_files() -> list[str]:
    if not _pxdepth_available():
        return []
    return [f for f in folder_paths.get_filename_list(DEPTH_FOLDER)
            if _PXDEPTH_FILE_RE.search(f)]


class PXDepthEstimator(DepthEstimator):
    """Adapter for PXDepth.

    Weights live in ComfyUI's ``depth`` model folder; nothing here touches the
    network. The ``pxdepth`` stack is imported lazily at construction.

    The model's raw ``forward`` (normalized log-depth + finite mask) is used
    directly; no MoGe-2 reference is needed for relative depth, so the adapter
    never loads a second model. The image is cropped up to one patch (14 px)
    on the long sides to the largest patch-multiple size, run, and the depth
    is restored to the source resolution. Pixels the model marks as invalid
    (low finite probability) are set to ``inf`` so the pipeline treats them as
    far, like sky. The log-depth is exponentiated to a positive pseudo-metric:
    the pipeline's ``-log`` plus affine-invariant percentile stretch then cancel
    the transform exactly, keeping the true log-depth spacing.
    """

    def __init__(self, model_file: str):
        self.model_file = model_file

        try:
            from pxdepth import PXDepth
        except ModuleNotFoundError as e:
            raise RuntimeError(
                "PXDepth support requires the `pxdepth` package; install it with:\n"
                "  pip install --no-deps \"git+https://github.com/yuanzhy29/PXDepth.git\"\n"
                "and requires torch, einops, numpy, and utils3d."
            ) from e

        main_path = folder_paths.get_full_path_or_raise(DEPTH_FOLDER, model_file)
        self.main_path = main_path

        net = PXDepth.from_pretrained(main_path, strict=True)

        device = mm.get_torch_device()
        net = net.to(device).eval()
        # Encoder attention blocks arrive in fp32 from the caller, so the default
        # MemEffAttention never crosses the fp16/bf16 flash-attn gate; this
        # wrapper selects Flash-Attention from the linear-layer outputs instead.
        net.enable_pytorch_native_sdpa()

        self.net = net
        logging.info("ImageXR: loaded PXDepth from %s", main_path)

    @torch.no_grad()
    def predict(self, image: torch.Tensor, f_px: Optional[float] = None) -> DepthResult:
        device = mm.get_torch_device()
        if next(self.net.parameters()).device != device:
            self.net.to(device)
        h_in, w_in = image.shape[-2:]

        patch = self.net.patch_size
        h_work, w_work = (h_in // patch) * patch, (w_in // patch) * patch
        if h_work == 0 or w_work == 0:
            raise RuntimeError("PXDepth needs at least one patch (%d px) per side" % patch)

        model_image = image.to(device).unsqueeze(0)
        if (h_work, w_work) != (h_in, w_in):
            model_image = model_image[:, :, :h_work, :w_work]

        output = self.net(model_image)
        depth = output["depth_log1p_affine_invariant"][0].float()
        mask = output["mask"][0].float()
        if (h_in, w_in) != mask.shape:
            mask = F.interpolate(
                mask[None, None], size=(h_in, w_in), mode="bilinear", align_corners=False
            )[0, 0]
        if (h_in, w_in) != depth.shape:
            depth = F.interpolate(
                depth[None, None], size=(h_in, w_in), mode="bilinear", align_corners=False
            )[0, 0]
        # 输出已是 log1p 仿射不变深度；exp 还原为正数伪米制，避免管线二次取
        # 对数扭曲间距，并保证非正值不会变成 NaN。clamp 防 exp 溢出。
        depth = torch.exp(depth.clamp(-30.0, 30.0))
        depth = depth.masked_fill(mask < 0.5, float("inf")).cpu()

        return DepthResult(
            depth=depth,
            focallength_px=None,
            inverse_depth=None,
        )

    def release(self) -> None:
        """Move the weights off the GPU; the next predict reloads them."""
        release_to_cpu(self.net)


def create_estimator(model_file: str) -> DepthEstimator:
    main_path = folder_paths.get_full_path_or_raise(DEPTH_FOLDER, model_file)
    est = _ESTIMATORS.get(main_path)
    if est is None:
        est = PXDepthEstimator(model_file)
        _ESTIMATORS[main_path] = est
    return est
