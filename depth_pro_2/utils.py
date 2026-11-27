#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Trimmed vendoring: only what depth_pro_2.model needs. The upstream helpers that
require ``av``/``pillow_heif`` (load_rgb, upright, ...) are dropped; ComfyUI feeds
the model its own tensors."""

from __future__ import annotations

import torch


def default_device() -> torch.device:
    """CUDA if it is available, then MPS, then the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
