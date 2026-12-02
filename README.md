# ComfyUI-ImageXR

**[English](README.md)** | [中文](README_CN.md)

This project implements a mono-to-stereo pipeline: it produces metric depth from a monocular image using a depth estimation model, synthesizes corrected left/right eye images, and lets you view the result directly in a headset via WebXR. The entire flow runs inside ComfyUI.

## Example workflow

A ready-made workflow (depth estimation + stereo synthesis + VR viewer, with a depth preview):

![Example workflow](assets/workflow-preview.png)

- [workflows/ImageXR.json](workflows/ImageXR.json) — load it in ComfyUI (drag & drop or the node-template dialog)

## Nodes

This custom node pack provides three nodes:

- **ImageXR Mono To Depth**: runs depth estimation only and outputs `depth` (metric depth payload, `inf` for invalid pixels), `depth_preview` (colored hot=near / cool=far preview), `depth_normal` (per-pixel unit normal from MoGe, ignored by other backends), and `normal_preview` (RGB normal map preview, black when no normals are present). Only this step calls the depth model.
- **ImageXR Depth To Stereo**: runs disparity synthesis only and outputs `stereo`, plus optional outputs — `disocclusion_mask` (2W-wide mask matching the stereo layout: 1.0 = that eye found no valid source in the pixel; left half = left eye, right half = right eye), `left_mask` / `right_mask` (per-eye (H, W) masks: 1.0 = that eye found no valid source in the pixel, 0.0 = that eye has a crossing) and `depth_preview` (the final processed depth used by the warp: hot = near, cool = far, black = invalid). `disocclusion_mask` stitches `left_mask` and `right_mask` into the stereo grid. Changing strength, depth_processing, range_expand, gate_refine, adaptive_reach or mask re-runs only this node — it never triggers the depth model again. Additionally emits `left_disparity` / `right_disparity` jet images (per-eye rectilinear warp displacement; hot = strong pop-out, cool = flat).
- The split path (Mono To Depth → Depth To Stereo) also forwards the normal through the `depth_normal` DepthSocket output (ignored by other backends).
- **MoGe normal map**: the MoGe-3 estimator also returns a per-pixel unit normal (H, W, 3) and now uses it to sharpen silhouette transitions in the warp; visible via the DepthResult normal field (ignored by other backends).
- **range_expand toggle** (ImageXR Depth To Stereo): turns the range-expansion + center-bias + push-back preparation (the step that pops the subject out and recedes the far field) on/off. Default off (only depth_processing/gate/reach/strength apply by default). Turn it on if you want the pop-out chain back.
- **depth_processing toggle** (ImageXR Depth To Stereo): turns the RGB-guided bilateral + edge-adaptive-blur preparation chain on/off. Default on (raw clamped depth + optional normal fusion). Turn it off if you want to skip this chain.
- **ImageXR VR Viewer**: the required output node. Previews the side-by-side stereo image, saves the left/right eye images to `output/imagexr/latest/`, and provides a "Web XR" button.

## Images and subject

Input is a single image (when batch input is provided, the first image is used).

When a mask is connected (e.g. `LoadImageMask` with channel=A), the convergence-plane estimation is applied only within the subject region; the background keeps its original gradients, and the output is RGB.
If an RGBA image is passed directly, the output is RGBA; the subject can float in front of the real environment in perspective (AR) mode.
When both are connected, the mask takes priority, and the output is RGB.

## Parameters

- **model**: depth model weights. The node only lists files that actually exist in the `models/depth/` directory; no default option is provided.
- **strength** (default 0.009): foreground pop-out magnitude, roughly 0.004 (weak) / 0.006 (medium) / 0.009 (strong), expressed as a fraction of the shorter image dimension.
- **ipd_mm** (default 40.0): effective interpupillary distance in mm. When the depth estimator (Depth Pro 2 / MoGe) reports a focal length, the strict warp scales disparity by the physical scale `f_px * (ipd_mm / 1000)` (px per 1/m); backends without a focal (DA3 / PXDepth) keep the flat stylized scale.
- **auto_strength** (default on): when a focal length is available, the strict warp uses the physical scale directly (strength slider bypassed); turn it off to use only manual strength (focal and IPD ignored). Without a focal, manual strength applies either way.
- **view_mode** (default `flat`): optional 7-level view preset on ImageXR Depth To Stereo (center = flat / level view). Negative levels (`-30` / `-20` / `-10`) mimic a camera looking down, adding a light degree-scaled depth-dependent downward vertical offset; positive levels (`10` / `20` / `30`) mimic a camera tilted up, adding the upward counterpart. The offsets ride on top of the strict warp — no real camera pose is inferred.
- **fill_mode** (default `auto`): optional mode on ImageXR Depth To Stereo. `auto` (default): the warp algorithm fills exposed gap pixels with reflected strips. `edit`: the algorithm skips the fill and the `disocclusion_mask` / `left_mask` / `right_mask` outputs mark exactly which pixels the edit model should inpaint — the stereo image paints unreliable pixels green (no painted edge fill), flagged by those masks; the edit model repairs them.
- **pixels_mp** (default 2.0, 0 means no scaling): the working resolution budget (in megapixels) for the depth estimation stage. The image is scaled to this budget before depth estimation; stereo rendering still uses the original size.
- **depth_processing** (default on): turns the RGB-guided bilateral + edge-adaptive-blur preparation chain on/off. With normalization hidden (internal), it keeps the raw clamped depth + optional normal fusion.
- **range_expand** (default off): turns the range-expansion + center-bias + push-back preparation on/off. With normalization hidden, the warp always consumes the raw clamped depth. Turn range_expand on if you want the pop-out chain back.
- **gate_refine** (default on): optional soft-boundary refinement (gate map + smoothed residual) for cleaner hair/fabric edges.
- **adaptive_reach** (default on): optional per-block warp reach derived from propagation spread instead of the flat max+2 width.
- **depth_mapping** (default `raw`): selects how the processed depth is mapped — `raw` (pure -z direction flip, no compression), `log` (-log z, legacy log compression), `sqrt` (-sqrt z, soft sublinear compression) or `normalized` (-z / max z, linear scaling). The geometric warp always consumes the clamped raw metric depth via a strict 1/z shift; the mapping drives the processed depth used for the occlusion scan / preview / meta. Available on Depth To Stereo.

## Depth models

Weights are placed in `ComfyUI/models/depth/`.

| Model | File | Size | Notes |
|---|---|---|---|
| Depth Pro 2 S | `depthpro2-s-*.pt` | 97 MB | Research license |
| Depth Pro 2 B | `depthpro2-b-*.pt` | 386 MB | Research license |
| Depth Pro 2 L | `depthpro2-l-*.pt` | 1.3 GB | Research license |
| Depth Pro 2 H+ | `depthpro2-h-*.pt` | 3.5 GB | Research license |
| Depth Pro 2 FOV | `depthpro2-fov-*.pt` | 94 MB | Focal estimation aid; auto-detected and not listed in the dropdown |
| MoGe 3 vitl | `moge-3-vitl-*.pt` | 1.5 GB | Requires moge + flex_gemm |
| MoGe 3 vitg | `moge-3-vitg-*.pt` | 5.0 GB | Requires moge + flex_gemm |
| DA3Mono-Large | `da3mono-large-*.safetensors` | 1.3 GB | Requires depth-anything-3 (no camera head, focal unavailable) |
| PXDepth Large | `pxdepth-*.pt` | 2.7 GB | Requires pxdepth + utils3d (relative depth, focal unavailable; the library itself is unlicensed — see the note below) |

**Download links**

- Depth Pro 2 S: `https://ml-site.cdn-apple.com/models/depth-pro-2/depthpro2-s-bgcc6f8bg3.pt`
- Depth Pro 2 B: `https://ml-site.cdn-apple.com/models/depth-pro-2/depthpro2-b-xb7m9egktw.pt`
- Depth Pro 2 L: `https://ml-site.cdn-apple.com/models/depth-pro-2/depthpro2-l-tegstu7fim.pt`
- Depth Pro 2 H+: `https://ml-site.cdn-apple.com/models/depth-pro-2/depthpro2-h-eivtm5w7m5.pt`
- Depth Pro 2 FOV: `https://ml-site.cdn-apple.com/models/depth-pro-2/depthpro2-fov-ew55zg4kq7.pt`
- MoGe 3 vitl: `https://huggingface.co/Ruicheng/moge-3-vitl`
- MoGe 3 vitg: `https://huggingface.co/Ruicheng/moge-3-vitg`
- DA3Mono-Large: `https://huggingface.co/depth-anything/DA3MONO-LARGE`
- PXDepth Large: `https://huggingface.co/yuanzhy29/PXDepth`

## Dependencies

No default backend is provided; each backend is installed on demand, as described in `requirements.txt` (all lines commented out — run them manually, one line at a time). Dependencies already bundled with the ComfyUI environment are not listed in the file.

**The PXDepth library itself is not distributed with this project** (the repository provides no license): this project only ships its adapter. Users must obtain authorization on their own and install the PXDepth library, or use another depth model.

- **Depth Pro 2**: install `depth_pro_2` via a dependency (`pip install --no-deps "git+https://github.com/apple-aiml-research/ml-depth-pro-2"`); also requires `timm>=1.0.27`, `huggingface_hub`, `pillow-heif`
- **DA3**: `depth-anything-3` + omegaconf, addict, imageio, opencv-python
- **MoGe**: `moge` + `utils3d-moge`; MoGe-3 additionally requires `flex_gemm` + `triton>=3.2`
- **PXDepth**: this project only ships an adapter (`depth/pxdepth_adapter.py`, original code). The PXDepth library itself is unlicensed and is not distributed with this project; users must obtain authorization on their own and install it: `pxdepth` + `utils3d`

## VR side

This project currently supports and is tested only on **Quest 3**; compatibility with other devices has not been verified.

Start ComfyUI over HTTPS, then open the ComfyUI address in the Quest 3 browser.
WebXR requires a secure context and is only available over HTTPS pages.

After running the workflow, click "Web XR" in the `ImageXR VR Viewer` node.
In perspective (AR) mode, toggle in the headset via the eye icon at the bottom of the screen; the preference is remembered.

Common controls: push the stick forward/back to zoom in/out; pinch-drag the screen; trigger-drag the corner points to scale; right B / left Y to exit.

Tip: the viewer requests a 120 Hz session from Quest 3 (falling back to the default when unsupported) and logs the actual rate from `session.frameRate`; Meta Quest Browser usually presents 72 Hz by default.

## Inspiration and references

- [ComfyUI-SHARP-Gaussian-Stereo](https://github.com/Well-Made/ComfyUI-SHARP-Gaussian-Stereo) (Well-Made): the inspiration and the design reference for this project's nodes.
- [moonlight-android-xr](https://github.com/Gilleece/moonlight-android-xr) (Gilleece): a GameStream client for OpenXR headsets that renders per-eye disparity from depth maps; the reference for this project's disparity synthesis algorithm.

## License

This project and its dependencies each follow their own licenses; please verify them individually when distributing or re-using.

- **depth_pro_2** (Apple ml-depth-pro-2, installed via dependency in site-packages): the license for the software code and the model weights ships with the package — `LICENSE` (Apple license, software code) and `LICENSE_MODEL` (research license, model weights) are both in `depth_pro_2-0.1.dist-info/licenses/` under site-packages; the weights themselves (`models/depth/*.pt`) are under the research license — non-commercial scientific research only, not for commercial products or services, and must retain the license text and copyright notice.
- **MoGe** (Microsoft, MIT): `microsoft/MoGe` and `EasternJournalist/utils3d-moge`, both MIT licensed. MoGe-3 additionally requires `flex_gemm` (`JeffreyXiang/FlexGEMM`, MIT licensed) and triton>=3.2.
- **Depth Anything 3** (ByteDance-Seed, Apache 2.0): `depth-anything-3` is under the Apache License 2.0 and must retain the NOTICE.
- **PXDepth** (yuanzhy29/PXDepth): the library repository itself provides no license; this project does **not** ship the PXDepth library or PXDepth model weights (`models/depth/*.pt`) with distribution. You **must not** use or redistribute the PXDepth library or weights without the author's authorization.

`depth/pxdepth_adapter.py` is adapter code written by this project's author for PXDepth (original copyright, distributable) and contains no code from the PXDepth repository; at runtime it calls the PXDepth library via `from pxdepth import PXDepth`. Users must obtain authorization for PXDepth on their own and install the library. If authorization is not obtained, stop using PXDepth-related features.
- **web/vendor/three.module.js** (three.js r170, MIT): a local vendor copy, following the Three.js MIT license.
- The original code and this README of this project are under the MIT License (see `LICENSE`). This applies only to the project's own original code — it does not cover third-party dependencies, model weights, or third-party vendor files.
