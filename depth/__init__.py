from __future__ import annotations

import os
import re

from .base import DepthEstimator, DepthResult
from .depth_pro_2_adapter import _FOV_FILE_RE
from .depth_pro_2_adapter import create_estimator as _create_pro_2
from .depth_pro_2_adapter import list_model_files as _list_pro_2
from .moge_adapter import create_estimator as _create_moge
from .moge_adapter import list_model_files as _list_moge
from .da3_adapter import create_estimator as _create_da3
from .da3_adapter import list_model_files as _list_da3
from .pxdepth_adapter import create_estimator as _create_pxdepth
from .pxdepth_adapter import list_model_files as _list_pxdepth

import folder_paths

__all__ = ["DepthEstimator", "DepthResult", "create_estimator", "list_model_files", "fingerprint_model_files"]

_MOGE_FILE_RE = re.compile(r"moge-([123])-.*\.pt$")
_DA3_FILE_RE = re.compile(r"(da3mono|da3metric)-large-.*\.safetensors$")
_PXDEPTH_FILE_RE = re.compile(r"pxdepth-.*\.pt$")

# Only one depth model stays on the compute device. Switching backends moves
# the previous one to CPU; its adapter cache keeps the object so switching
# back does not reload the weights from disk.
_ACTIVE: DepthEstimator | None = None


def list_model_files() -> list[str]:
    return sorted(_list_pro_2() + _list_moge() + _list_da3() + _list_pxdepth())


def create_estimator(model_file: str) -> DepthEstimator:
    global _ACTIVE
    # Release the previous backend before constructing a new one: loading the
    # next model while the old one still holds VRAM can OOM on large models.
    if _ACTIVE is not None and getattr(_ACTIVE, "model_file", None) != model_file:
        _ACTIVE.release()
        _ACTIVE = None
    base = os.path.basename(model_file)
    if _MOGE_FILE_RE.search(base):
        est = _create_moge(model_file)
    elif _DA3_FILE_RE.search(base):
        est = _create_da3(model_file)
    elif _PXDEPTH_FILE_RE.search(base):
        est = _create_pxdepth(model_file)
    else:
        est = _create_pro_2(model_file)
    _ACTIVE = est
    return est


def fingerprint_model_files(model_file: str) -> list:
    """File fingerprints for the weight files a run depends on.

    Size/mtime, not content hash: checkpoints can be multi-GB and fingerprints
    run on every prompt. Depth Pro 2 also loads a shared FOV checkpoint chosen
    by name pattern, so it is fingerprinted too.
    """
    main_path = folder_paths.get_full_path("depth", model_file)
    if main_path is None:
        return [model_file]
    st = os.stat(main_path)
    parts = [model_file, st.st_size, st.st_mtime_ns]
    base = os.path.basename(model_file)
    if not _MOGE_FILE_RE.search(base) and not _DA3_FILE_RE.search(base) and not _PXDEPTH_FILE_RE.search(base):
        fov_file = next((f for f in folder_paths.get_filename_list("depth") if _FOV_FILE_RE.search(f)), None)
        if fov_file:
            fov_path = folder_paths.get_full_path("depth", fov_file)
            st = os.stat(fov_path)
            parts.append((fov_file, st.st_size, st.st_mtime_ns))
    return parts

