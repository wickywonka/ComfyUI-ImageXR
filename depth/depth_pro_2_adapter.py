from __future__ import annotations

import logging
import os
import re
from typing import Optional

import torch
import folder_paths

from comfy import model_management as mm
from comfy.model_patcher import ModelPatcher

from depth_pro_2 import PRESETS, DepthPro2
from depth_pro_2.model import load_checkpoint
from .base import DepthEstimator, DepthResult

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# ComfyUI model folder registered in the package __init__ (models/depth).
DEPTH_FOLDER = "depth"

_SIZE_FILE_RE = re.compile(r"depthpro2-([sbhl](?:\+)?)-.+\.pt")
_FOV_FILE_RE = re.compile(r"depthpro2-fov-.+\.pt")

_ESTIMATORS: dict[str, "DepthPro2Estimator"] = {}


def list_model_files() -> list[str]:
    """Selectable Depth Pro 2 weight files in models/depth (FOV file excluded,
    it is auxiliary and shared)."""
    return [
        f for f in folder_paths.get_filename_list(DEPTH_FOLDER)
        if _SIZE_FILE_RE.search(f)
    ]


def _preset_for_file(model_file: str) -> str:
    size = _SIZE_FILE_RE.search(os.path.basename(model_file)).group(1)
    name = f"depthpro2-{size}"
    if name not in PRESETS:
        raise ValueError(f"Unsupported Depth Pro 2 size '{size}' in {model_file!r}")
    return name


class DepthPro2Estimator(DepthEstimator):
    """Adapter for Apple Depth Pro 2.

    Weights come from the ComfyUI ``depth`` model folder (models/depth);
    nothing here touches the network. The model body is a plain ``nn.Module``
    wrapped in a ComfyUI ``ModelPatcher`` so VRAM is shared with the rest of
    the UI.
    """

    def __init__(self, model_file: str):
        self.model_file = model_file
        self.name = _preset_for_file(model_file)
        config = PRESETS[self.name]

        # Combo value is untrusted; resolve through the folder_paths resolver.
        main_path = folder_paths.get_full_path_or_raise(DEPTH_FOLDER, model_file)
        self.main_path = main_path

        fov_path = None
        if config.fov_checkpoint_uri is not None:
            fov_file = next(
                (f for f in folder_paths.get_filename_list(DEPTH_FOLDER)
                 if _FOV_FILE_RE.search(f)),
                None,
            )
            if fov_file is None:
                raise FileNotFoundError(
                    f"No depthpro2-fov-*.pt in models/depth; the FOV estimator is required."
                )
            fov_path = folder_paths.get_full_path_or_raise(DEPTH_FOLDER, fov_file)
        self.fov_path = fov_path

        device = mm.get_torch_device()
        precision = torch.float32 if device.type == "cpu" else torch.bfloat16
        with torch.device("cpu"):
            model = DepthPro2(
                backbone_preset=config.backbone_preset,
                reassembled_blocks=config.reassembled_blocks,
                cross_frame_blocks=config.cross_frame_blocks,
                dims_reassemble=config.dims_reassemble,
                dim_decoder=config.dim_decoder,
                fov=fov_path is not None,
                precision=precision,
            )
        state_dict = load_checkpoint(main_path)
        if fov_path is not None:
            fov_state = load_checkpoint(fov_path)
            state_dict.update({f"fov.{k}": v for k, v in fov_state.items()})
        model.load_state_dict(state_dict, strict=True)
        model.eval()

        self.patcher = ModelPatcher(model, load_device=device, offload_device="cpu")
        self._norm = None
        logging.info("ImageXR: loaded %s from %s", self.name, main_path)

    def predict(self, image: torch.Tensor, f_px: Optional[float] = None) -> DepthResult:
        device = mm.get_torch_device()
        mm.load_model_gpu(self.patcher)
        model = self.patcher.model

        x = image.to(device, non_blocking=True).float()
        if self._norm is None or self._norm[0].device != device:
            mean = torch.tensor(IMAGENET_MEAN, device=device).view(3, 1, 1)
            std = torch.tensor(IMAGENET_STD, device=device).view(3, 1, 1)
            self._norm = (mean, std)
        mean, std = self._norm
        x = (x - mean) / std

        pred = model.infer(x, f_px=f_px)
        depth = pred["depth"]
        focal = pred["focallength_px"]
        return DepthResult(
            depth=depth.float().cpu() if depth is not None else torch.empty(0),
            focallength_px=float(focal) if focal is not None else None,
            inverse_depth=pred["inverse_depth"].float().cpu()
            if pred["inverse_depth"] is not None
            else None,
        )

    def release(self) -> None:
        """Free cached allocator blocks only.

        Depth Pro 2 runs behind a ComfyUI ModelPatcher. Moving the inner module
        to CPU by hand invalidates the patcher's load bookkeeping, and the next
        load leaves some weights in float32 while the input is bfloat16. ComfyUI
        offloads patched models safely on its own when VRAM is needed.
        """
        mm.soft_empty_cache()


def create_estimator(model_file: str) -> DepthEstimator:
    main_path = folder_paths.get_full_path_or_raise(DEPTH_FOLDER, model_file)
    est = _ESTIMATORS.get(main_path)
    if est is None:
        est = DepthPro2Estimator(model_file)
        _ESTIMATORS[main_path] = est
    return est
