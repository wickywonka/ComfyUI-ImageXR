from __future__ import annotations

import logging
import math
import os
import re
from typing import Optional

import torch
import folder_paths
from comfy import model_management as mm

from .base import DepthEstimator, DepthResult, release_to_cpu

# Registered in ComfyUI model folder ``models/depth``.
DEPTH_FOLDER = "depth"

_MOGE_VERSION_RE = re.compile(r"moge-([123])-.*\.pt$")

_ESTIMATORS: dict[str, "MoGeEstimator"] = {}


def list_model_files() -> list[str]:
    return [f for f in folder_paths.get_filename_list(DEPTH_FOLDER)
            if _MOGE_VERSION_RE.search(f)]


def _version_for_file(model_file: str) -> str:
    m = _MOGE_VERSION_RE.search(os.path.basename(model_file))
    if m is None:
        raise ValueError(f"Unrecognized MoGe checkpoint name: {model_file!r}")
    return f"v{m.group(1)}"


class MoGeEstimator(DepthEstimator):
    """Adapter for Microsoft MoGe (v1/v2/v3).

    Weights live in ComfyUI's ``depth`` model folder; nothing here touches the
    network. Native MoGe dependencies (``moge``, ``utils3d_moge``, and for
    MoGe-3 the sparse-refinement stack) are imported lazily at construction.

    The model is kept resident on the active device; there is no offloading
    (MoGe is a single on-demand auxiliary model in this pipeline).
    """

    def __init__(self, model_file: str):
        self.model_file = model_file
        self.version = _version_for_file(model_file)

        try:
            from moge.model import import_model_class_by_version
        except ModuleNotFoundError as e:
            raise RuntimeError(
                "MoGe support requires the `moge` package. Install it with:\n"
                "  pip install --no-deps \"git+https://github.com/microsoft/MoGe.git\"\n"
                "plus its runtime deps (utils3d_moge, and flex_gemm for MoGe-3)."
            ) from e

        main_path = folder_paths.get_full_path_or_raise(DEPTH_FOLDER, model_file)
        self.main_path = main_path

        if self.version == "v3":
            try:
                import flex_gemm  # noqa: F401
            except ModuleNotFoundError as e:
                raise RuntimeError(
                    "MoGe-3 requires the `flex_gemm` package; install it with:\n"
                    "  pip install --no-deps \"flex_gemm @ git+https://github.com/JeffreyXiang/FlexGEMM.git@b2fadb29d41846c7981ade6801ffc689fae119cf\"\n"
                    "plus triton>=3.2."
                ) from e

        device = mm.get_torch_device()
        cls = import_model_class_by_version(self.version)
        model = cls.from_pretrained(main_path)
        model = model.to(device).eval()

        self.model = model
        logging.info("ImageXR: loaded MoGe %s from %s", self.version, main_path)

    def predict(self, image: torch.Tensor, f_px: Optional[float] = None) -> DepthResult:
        device = mm.get_torch_device()
        if next(self.model.parameters()).device != device:
            self.model.to(device)
        model = self.model

        x = image.to(device, non_blocking=True).float()
        use_fp16 = device.type != "cpu"
        infer_kwargs: dict = dict(
            resolution_level=9,
            use_fp16=use_fp16,
        )
        if self.version == "v3":
            infer_kwargs["refine_steps"] = 3   # MoGe-3 sparse 3D refinement
        if f_px and f_px > 0:
            # known camera focal -> horizontal FOV in degrees
            w = image.shape[-1]
            infer_kwargs["fov_x"] = math.degrees(2.0 * math.atan((w / 2.0) / float(f_px)))

        output = model.infer(x, **infer_kwargs)
        depth = output["depth"]
        intrinsics = output.get("intrinsics")

        focal_px = None
        if intrinsics is not None:
            # intrinsics are normalized (focal in half-diagonal units); convert to px.
            fx = float(intrinsics[0, 0])
            _, w = depth.shape[-2:]
            fov_x = 2.0 * math.atan(0.5 / max(fx, 1e-9))
            focal_px = (w / 2.0) / math.tan(fov_x / 2.0)

        normal = output.get("normal")
        if normal is not None:
            normal = torch.nan_to_num(normal.float().cpu())
        return DepthResult(
            depth=depth.float().cpu(),
            focallength_px=focal_px,
            inverse_depth=None,
            normal=normal,
        )

    def release(self) -> None:
        """Move the weights off the GPU; the next predict reloads them."""
        release_to_cpu(self.model)


def create_estimator(model_file: str) -> DepthEstimator:
    main_path = folder_paths.get_full_path_or_raise(DEPTH_FOLDER, model_file)
    est = _ESTIMATORS.get(main_path)
    if est is None:
        est = MoGeEstimator(model_file)
        _ESTIMATORS[main_path] = est
    return est
