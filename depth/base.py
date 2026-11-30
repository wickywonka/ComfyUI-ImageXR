from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import torch


def release_to_cpu(model) -> None:
    """Best-effort offload of a model module to CPU and free the GPU cache.

    Called when another depth backend becomes active; the next predict moves
    the module back to the compute device. Failures are non-fatal: the model
    simply stays where it is and ComfyUI's own memory management applies.
    """
    try:
        model.to("cpu")
    except Exception:
        return
    try:
        from comfy import model_management as mm
        mm.soft_empty_cache()
    except Exception:
        pass


@dataclass
class DepthResult:
    """Metric depth at the input image's native resolution.

    depth: (H, W) float32 on CPU, meters along the optical axis. Pixels with no
    finite estimate (e.g. sky) may carry inf/NaN; consumers must clamp.
    focallength_px: focal length in input pixels (both axes), or None if the
    estimator has no focal information and depth is scale-free.
    inverse_depth: (H, W) focal-normalized inverse depth, or None.
    """

    depth: torch.Tensor
    focallength_px: Optional[float]
    inverse_depth: Optional[torch.Tensor] = None
    normal: Optional[torch.Tensor] = None  # (H, W, 3) unit normal, or None when unavailable


class DepthEstimator(ABC):
    """Generic monocular depth estimator.

    New backends plug in by subclassing this and wiring it into the backend
    registry in ``depth/__init__.py``; nothing else in the package touches
    model code.
    """

    @abstractmethod
    def predict(self, image: torch.Tensor, f_px: Optional[float] = None) -> DepthResult:
        """Estimate depth for one image.

        Args:
            image: (3, H, W) float32 in [0, 1] on CPU.
            f_px: Focal length in input pixels; None lets the estimator pick
                (auto FOV estimation when it supports one).
        """

    def release(self) -> None:
        """Move the model off the compute device; the next predict reloads it.

        Default no-op for adapters that manage their own memory.
        """
