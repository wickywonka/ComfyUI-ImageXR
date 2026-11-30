from __future__ import annotations

import logging
import os
import re
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
import folder_paths
from comfy import model_management as mm
from safetensors.torch import load_file

from .base import DepthEstimator, DepthResult, release_to_cpu

# Registered in ComfyUI model folder ``models/depth``.
DEPTH_FOLDER = "depth"

_DA3_FILE_RE = re.compile(r"(da3mono-large|da3metric-large)-.*\.safetensors$")

_ESTIMATORS: dict[str, "DA3Estimator"] = {}


def list_model_files() -> list[str]:
    return [f for f in folder_paths.get_filename_list(DEPTH_FOLDER)
            if _DA3_FILE_RE.search(f)]


class DA3Estimator(DepthEstimator):
    """Adapter for Depth Anything 3 (DA3Mono-Large; DA3Metric-Large later).

    Weights live in ComfyUI's ``depth`` model folder; nothing here touches the
    network. The heavy ``depth_anything_3`` stack is imported lazily at
    construction; the adapter bypasses the upstream API/export chain on purpose
    (only the backbone + head run).
    """

    def __init__(self, model_file: str):
        self.model_file = model_file
        m = _DA3_FILE_RE.search(os.path.basename(model_file))
        self.variant = m.group(1)

        try:
            from depth_anything_3.cfg import create_object, load_config
            from depth_anything_3.registry import MODEL_REGISTRY
        except ModuleNotFoundError as e:
            raise RuntimeError(
                "DA3 support requires the `depth-anything-3` package; install it with:\n"
                "  pip install --no-deps \"git+https://github.com/ByteDance-Seed/depth-anything-3.git\"\n"
                "and requires torch>=2, torchvision, einops, omegaconf, addict, imageio, tqdm, opencv."
            ) from e

        main_path = folder_paths.get_full_path_or_raise(DEPTH_FOLDER, model_file)
        self.main_path = main_path

        config = load_config(MODEL_REGISTRY[self.variant])
        net = create_object(config)
        weights = load_file(main_path)
        stripped = {k[len("model."):]: v for k, v in weights.items()}
        net.load_state_dict(stripped, strict=True)

        device = mm.get_torch_device()
        net = net.to(device).eval()

        self.net = net
        self._processor = None  # lazy: avoids multiprocessing import for headless test paths
        logging.info("ImageXR: loaded DA3 %s from %s", self.variant, main_path)

    def _get_processor(self):
        if self._processor is None:
            from depth_anything_3.utils.io.input_processor import InputProcessor
            self._processor = InputProcessor()
        return self._processor

    @torch.no_grad()
    def predict(self, image: torch.Tensor, f_px: Optional[float] = None) -> DepthResult:
        device = mm.get_torch_device()
        if next(self.net.parameters()).device != device:
            self.net.to(device)
        processor = self._get_processor()

        img = image.detach().permute(1, 2, 0).float()   # (H, W, 3) CPU
        h_in, w_in = img.shape[:2]
        arr = (img.clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)

        imgs, _, _ = processor(
            [arr],
            process_res=max(h_in, w_in),
            process_res_method="upper_bound_resize",
            num_workers=1,
            sequential=True,
        )
        imgs = imgs.to(device, non_blocking=True)[None].float()   # (1, 1, 3, H, W)

        amp = device.type == "cuda"
        autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu",
                            dtype=autocast_dtype if amp else torch.bfloat16,
                            enabled=amp):
            output = self.net(imgs, None, None, [], False, False, "first")

        depth = output["depth"].float().detach().cpu()      # (1, 1, H, W)
        depth = depth[0, 0]
        if depth.shape[0] != h_in or depth.shape[1] != w_in:
            depth = F.interpolate(depth[None, None], size=(h_in, w_in),
                                  mode="bilinear", align_corners=False)[0, 0]

        return DepthResult(
            depth=depth,
            focallength_px=None,   # DA3Mono has no camera head; no focal available
            inverse_depth=None,
        )

    def release(self) -> None:
        """Move the weights off the GPU; the next predict reloads them."""
        release_to_cpu(self.net)


def create_estimator(model_file: str) -> DepthEstimator:
    main_path = folder_paths.get_full_path_or_raise(DEPTH_FOLDER, model_file)
    est = _ESTIMATORS.get(main_path)
    if est is None:
        est = DA3Estimator(model_file)
        _ESTIMATORS[main_path] = est
    return est
