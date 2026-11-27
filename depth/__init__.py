from __future__ import annotations

import os
import re

from .base import DepthEstimator, DepthResult
from .depth_pro_2_adapter import create_estimator as _create_pro_2
from .depth_pro_2_adapter import list_model_files as _list_pro_2
from .moge_adapter import create_estimator as _create_moge
from .moge_adapter import list_model_files as _list_moge
from .da3_adapter import create_estimator as _create_da3
from .da3_adapter import list_model_files as _list_da3

__all__ = ["DepthEstimator", "DepthResult", "create_estimator", "list_model_files"]

_MOGE_FILE_RE = re.compile(r"moge-([123])-.*\.pt$")
_DA3_FILE_RE = re.compile(r"(da3mono|da3metric)-large-.*\.safetensors$")


def list_model_files() -> list[str]:
    return sorted(_list_pro_2() + _list_moge() + _list_da3())


def create_estimator(model_file: str) -> DepthEstimator:
    base = os.path.basename(model_file)
    if _MOGE_FILE_RE.search(base):
        return _create_moge(model_file)
    if _DA3_FILE_RE.search(base):
        return _create_da3(model_file)
    return _create_pro_2(model_file)
