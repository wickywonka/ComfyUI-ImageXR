# ComfyUI-ImageXR

**[English](README.md)** | [中文](README_CN.md)

This project implements a mono-to-stereo pipeline: it produces metric depth from a monocular image using a depth estimation model, synthesizes corrected left/right eye images, and lets you view the result directly in a headset via WebXR. The entire flow runs inside ComfyUI.

## Example workflow

A ready-made workflow (depth estimation + stereo synthesis + VR viewer, with a depth preview):

![Example workflow](assets/workflow-preview.png)

- [workflows/ImageXR.json](workflows/ImageXR.json) — load it in ComfyUI (drag & drop or the node-template dialog)

## Nodes

This custom node pack provides four nodes:

- **ImageXR Mono To Depth**: runs depth estimation only and outputs `depth`, `focal_px` (focal length in source-image pixels, 0 when the backend has no camera head) and a colored preview. Only this step calls the depth model.
- **ImageXR Depth To Stereo**: runs disparity synthesis only and outputs `stereo`, plus optional outputs — `disocclusion_mask` (the band behind the silhouette where neither eye could find a valid source; the stereo images fill the band from the bordering background, and the mask still marks it), `depth_preview` (the final processed depth used by the warp: hot = near, cool = far, black = invalid) and `geometry` (the display contract). Changing strength or mask re-runs only this node — it never triggers the depth model again.
- **ImageXR Mono To Stereo**: a merged version of the two steps above, with the same outputs as the split nodes. The split nodes are recommended.
The split path (Mono To Depth → Depth To Stereo) also forwards the normal through the new `depth_normal` DepthSocket output (ignored by other backends).
- **MoGe normal map**: the MoGe-3 estimator also returns a per-pixel unit normal (H, W, 3) and now uses it to sharpen silhouette transitions in the warp; visible via the DepthResult normal field (ignored by other backends).
- **range_expand toggle** (ImageXR Mono To Stereo / Depth To Stereo): turns the range-expansion + center-bias preparation (it amplifies the near side and compresses the far disparity) on/off. Default on (uses the traditional pop-out chain). Turn it off to skip that stage and feed the percentile-normalized depth (plus optional normal fusion) directly to the warp.
- **depth_processing toggle** (ImageXR Mono To Stereo / Depth To Stereo): turns the RGB-guided bilateral + edge-adaptive-blur preparation chain on/off. Default off (percentile normalization + optional normal fusion). Turn depth_processing on if you want the full preparation chain.
- **ImageXR VR Viewer**: the required output node. Previews the side-by-side stereo image, saves the left/right eye images to `output/imagexr/latest/`, and provides a "Web XR" button. With `geometry` connected it also saves `geometry.json`; the viewer sizes and places the plane as `W*D/f` from that contract.

## Images and subject

Input is a single image (when batch input is provided, the first image is used).

When a mask is connected (e.g. `LoadImageMask` with channel=A), the convergence-plane estimation is applied only within the subject region; the background keeps its original gradients, and the output is RGB.
If an RGBA image is passed directly, the output is RGBA; each eye's alpha is warped with the same coordinates as its RGB, so the cutout follows the parallax and the subject can float in front of the real environment in perspective (AR) mode.
When both are connected, the mask takes priority, and the output is RGB.

## Parameters

- **model**: depth model weights. The node only lists files that actually exist in the `models/depth/` directory; no default option is provided.
- **strength** (default 0.006): nominal disparity scale, roughly 0.004 (weak) / 0.006 (medium) / 0.009 (strong), expressed as a fraction of the shorter image dimension. Range expansion amplifies the near side, so the effective peak can exceed it. Used only when `stereo_baseline_mm = 0`.
- **pixels_mp** (default 2.0, 0 means no scaling): the working resolution budget (in megapixels) for the depth estimation stage. The image is scaled to this budget before depth estimation; stereo rendering still uses the original size.
- **stereo_baseline_mm** (default 0, off): physical interocular distance for calibrated parallax. When > 0 the per-eye shift follows f*B/z: the focal comes from Mono To Depth, or a viewer-matched virtual focal is used when the backend has none (DA3 / PXDepth). Range expansion and the far-disparity knee are skipped.
- **screen_distance_m** (default 0 = auto): plane placement. With a focal length the subject plane is clamped to 0.5-4 m; without one it stays at 1 m. A manual value (0.2-10 m) wins and the pair is synthesized for it.
- **virtual_near_m / virtual_far_m** (default 0.3 / 10 m): no-focal route only. The subject plane maps to the screen distance; near and far ends map logarithmically to these virtual depths.
- **depth_processing** (default off): turns the RGB-guided bilateral + edge-adaptive-blur preparation chain on/off (skipped by default, keeping percentile normalization + optional normal fusion).
- **range_expand** (default on): turns the range-expansion + center-bias preparation on/off (amplifies the near side and compresses the far disparity). Turn it off to feed the percentile-normalized depth (+ optional normal fusion) directly to the warp. Ignored whenever `stereo_baseline_mm` > 0: both calibrated routes need an untouched depth axis.

## Static alignment and limits

- The viewer places the plane from `geometry.json`: size `W*D/f` at distance `D`, so the image angular size is exactly `2*atan(W/(2f))`. The contract also carries `fov_h_deg` / `fov_v_deg`, so the node and the viewer cannot drift apart.
- After the first XR frame, the viewer estimates the headset IPD from the per-eye camera positions and reads the headset FOV from the projection matrix. Both go to the console and to the status label at the top-left of the image.
- If the headset IPD differs from `stereo_baseline_mm` by more than 5 mm, the console warns and the label marks `baseline mismatch`. The depth scale is off by the IPD ratio; re-synthesize with the headset IPD.
- The geometry is correct only at the nominal pose: the plane is world-locked, so head movement does not reveal new parallax. A true walk-around view needs depth reprojection.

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
