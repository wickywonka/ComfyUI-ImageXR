"""ComfyUI-ImageXR — monocular image to WebXR stereo.

ImageXR_MonoToDepth estimates metric depth (the expensive stage) and ImageXR_DepthToStereo
synthesizes the rectified left/right pair (the cheap stage); ImageXR_VR_Viewer is the
required output node.
"""

import os

import folder_paths
from typing_extensions import override

from comfy_api.latest import ComfyExtension

from .nodes import ImageXR_MonoToDepth, ImageXR_DepthToStereo, ImageXR_VR_Viewer

# Standard ComfyUI model folder: models/depth.
folder_paths.add_model_folder_path(
    "depth", os.path.join(folder_paths.models_dir, "depth")
)

WEB_DIRECTORY = "./web"


class ImageXRExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type]:
        return [ImageXR_MonoToDepth, ImageXR_DepthToStereo, ImageXR_VR_Viewer]


async def comfy_entrypoint() -> ImageXRExtension:
    return ImageXRExtension()
