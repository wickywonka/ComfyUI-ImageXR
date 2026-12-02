# ComfyUI-ImageXR

**[中文](README_CN.md)** | [English](README.md)

本项目实现从单目图像到立体视觉的流程：基于深度估计模型得到度量深度，合成校正后的左右眼图像，并通过 WebXR 在头显中直接查看。整个流程运行于 ComfyUI 环境之中。

## 示例工作流

现成的示例工作流（深度估计 + 立体合成 + VR 查看器，含深度预览）：

![示例工作流](assets/workflow-preview.png)

- [workflows/ImageXR.json](workflows/ImageXR.json) —— 在 ComfyUI 中加载（拖拽或模板对话框）

## 节点

本自定义节点提供三个节点：

- **ImageXR Mono To Depth**：仅执行深度估计，输出 `depth`（H, W 度量深度 payload，inf 表示无效像素）、`depth_preview`（彩色预览图，热色 = 近）、`depth_normal`（MoGe 逐像素单位法线，其他后端忽略）和 `normal_preview`（彩色法线预览，无法线时为黑）。只有这一步会调用深度模型。
- **ImageXR Depth To Stereo**：仅执行视差合成，输出 `stereo`（以及可选的 `disocclusion_mask` 输出 — 2W 并排输出的 mask，1.0 = 该眼在该像素无有效来源，左半 = 左眼、右半 = 右眼 —、`left_mask` / `right_mask` 输出 — 逐眼 (H, W) mask，1.0 = 该眼在该像素无有效来源、0.0 = 该眼有 crossing — 和 `depth_preview` 输出 — warp 实际使用的最终处理后的深度预览，热色 = 近，冷色 = 远，黑色 = 无效）。`disocclusion_mask` 将 `left_mask` 与 `right_mask` 拼接成 stereo 网格。修改 strength / depth_processing / range_expand / gate_refine / adaptive_reach / mask 时仅重跑此节点，不会再触发深度模型。另输出 `left_disparity` / `right_disparity` 两张 jet 视差图（每只眼睛有效 rectilinear warp 位移；hot = 强拉伸，cool = 平视）。
- **MoGe 法线图**：MoGe-3 也返回逐像素单元法线（H, W, 3),现已用于拧紧扭转边界，并通过 DepthResult.normal 暴露（其他后端忽略）。
- **ImageXR VR Viewer**：必需的输出节点。预览并排立体图，将左右眼图像保存至 `output/imagexr/latest/`，并提供「Web XR」按钮。

## 图像与主体

输入为单张图片（批量输入时取第一张）。

连接 mask（如 `LoadImageMask` 的 channel=A）后，收敛平面估计仅在主体区域内进行，背景保留其原始梯度，输出为 RGB。
直接传入 RGBA 图像时，输出为 RGBA；在透视（AR）模式下主体可悬浮于真实环境。
同时连接两者时，以 mask 为准，输出为 RGB。

## 参数

- **model**：深度模型权重。节点仅列出 `models/depth/` 目录中实际存在的文件；不提供默认选项。
- **strength**（默认 0.009）：前景弹出幅度，取值约为 0.004（弱）/ 0.006（中）/ 0.009（强），以图像较短边的比例表示。
- **ipd_mm**（默认 63.0）：有效瞳距（毫米）。当深度估计器（Depth Pro 2 / MoGe）输出焦距时，strict warp 的严格几何位移按物理标度 `f_px * (ipd_mm / 1000)`（像素 / (1/米)）缩放视差；无焦距的后端（DA3 / PXDepth）保持原风格化标度。
- **auto_strength**（默认 on）：在有焦距时，strict warp 按物理标度 `f_px * (ipd_mm/1000)` 自动估算强度（忽略 strength 滑杆）；关闭时则只使用手动 strength（忽略焦距与瞳距）。无焦距时始终回退到手动 strength。
- **view_mode**（默认 `flat`，平视）：Depth To Stereo 的可选 7 档视角档位（中间默认平视）。负档（`-30`/`-20`/`-10`）模拟俯视相机，在严格 warp 之上叠加轻量度数缩放的深度依赖向下竖直偏移；正档（`10`/`20`/`30`）模拟仰视相机，叠加轻量向上竖直偏移。均不推断真实相机姿态。
- **fill_mode**（默认 `auto`）：Depth To Stereo 的可选模式。`auto`（默认）：warp 算法用反射带填充显露 gap 像素；`edit`：算法跳过填充，`disocclusion_mask` / `left_mask` / `right_mask` 输出会标注出需要编辑模型 inpaint 的像素，stereo 图在这些像素上渲染纯绿色（无算法填充），由这些 mask 标注，编辑模型负责补全。
- **range_expand**（默认 `off`）：控制 range-expansion + center-bias + push-back 准备环节（让主体弹出并把远处压回去）。默认关闭，直接用原始 clamp 深度参与 warp；打开时才走 center-bias 链。
- **pixels_mp**（默认 2.0，0 表示不缩放）：深度估计阶段的工作分辨率预算，单位为百万像素。图片缩放至该预算后用于测深度，立体渲染仍使用原始尺寸。
- **depth_processing**（默认 on）：开关 RGB-guided bilateral + edge-adaptive-blur 预处理链（默认开启，保留 raw 钳深 + 可选 normal 融合）。
- **gate_refine**（默认 on）：可选软边缘精修（门控图 + 平滑残差），用于恢复软边缘细节、提高毛发/布料边缘精度。
- **adaptive_reach**（默认 on）：可选每块按传播分量计算 warp reach，替代固定 max+2 的宽度。
- **depth_mapping**（默认 `raw`）：选择 processed 深度的方向映射——`raw`（纯 -z 方向翻转，无压缩）、`log`（-log z 旧对数压缩）、`sqrt`（-sqrt z 柔和次线性压缩）或 `normalized`（-z / max z 线性缩放）。几何 warp 始终按严格 1/z 规则消费 clamp 后的原始度量深度；映射决定 occlusion scan / preview / meta 使用的 processed 深度。可用于 Depth To Stereo。

## 深度模型

权重统一放置在 `ComfyUI/models/depth/` 目录下。

| 模型 | 文件 | 大小 | 备注 |
|---|---|---|---|
| Depth Pro 2 S | `depthpro2-s-*.pt` | 97 MB | 研究许可 |
| Depth Pro 2 B | `depthpro2-b-*.pt` | 386 MB | 研究许可 |
| Depth Pro 2 L | `depthpro2-l-*.pt` | 1.3 GB | 研究许可 |
| Depth Pro 2 H+ | `depthpro2-h-*.pt` | 3.5 GB | 研究许可 |
| Depth Pro 2 FOV | `depthpro2-fov-*.pt` | 94 MB | 焦距估计辅助，自动识别且不列入下拉 |
| MoGe 3 vitl | `moge-3-vitl-*.pt` | 1.5 GB | 需 moge + flex_gemm |
| MoGe 3 vitg | `moge-3-vitg-*.pt` | 5.0 GB | 需 moge + flex_gemm |
| DA3Mono-Large | `da3mono-large-*.safetensors` | 1.3 GB | 需 depth-anything-3（无相机头，focal 不可用） |
| PXDepth Large | `pxdepth-*.pt` | 2.7 GB | 需 pxdepth + utils3d（相对深度，focal 不可用；库本身无许可证，见下方说明） |

**下载地址**

- Depth Pro 2 S：`https://ml-site.cdn-apple.com/models/depth-pro-2/depthpro2-s-bgcc6f8bg3.pt`
- Depth Pro 2 B：`https://ml-site.cdn-apple.com/models/depth-pro-2/depthpro2-b-xb7m9egktw.pt`
- Depth Pro 2 L：`https://ml-site.cdn-apple.com/models/depth-pro-2/depthpro2-l-tegstu7fim.pt`
- Depth Pro 2 H+：`https://ml-site.cdn-apple.com/models/depth-pro-2/depthpro2-h-eivtm5w7m5.pt`
- Depth Pro 2 FOV：`https://ml-site.cdn-apple.com/models/depth-pro-2/depthpro2-fov-ew55zg4kq7.pt`
- MoGe 3 vitl：`https://huggingface.co/Ruicheng/moge-3-vitl`
- MoGe 3 vitg：`https://huggingface.co/Ruicheng/moge-3-vitg`
- DA3Mono-Large：`https://huggingface.co/depth-anything/DA3MONO-LARGE`
- PXDepth Large：`https://huggingface.co/yuanzhy29/PXDepth`

## 依赖

不提供默认后端，每个后端按需安装，详见 `requirements.txt`（全部注释，请逐行手动执行）。ComfyUI 环境自带的依赖不在文件中列出。

**PXDepth 库本身不随本项目分发**（仓库未提供许可证）：本项目仅提供其适配器，使用者须自行取得授权并安装 PXDepth 库，或寻找其他深度模型。

- **Depth Pro 2**：通过依赖安装 `depth_pro_2`（`pip install --no-deps "git+https://github.com/apple-aiml-research/ml-depth-pro-2"`），另需 `timm>=1.0.27`、`huggingface_hub`、`pillow-heif`
- **DA3**：`depth-anything-3` + omegaconf、addict、imageio、opencv-python
- **MoGe**：`moge` + `utils3d-moge`；MoGe-3 另需 `flex_gemm` + `triton>=3.2`
- **PXDepth**：本项目只提供适配器（`depth/pxdepth_adapter.py`，自有代码）。PXDepth 库本身无许可证、不随本项目分发，需自行取得授权并安装：`pxdepth` + `utils3d`

## VR 端

本项目目前只支持并测试了 **Quest 3**；其他设备的兼容性未验证。

需要 HTTPS 协议启动 ComfyUI，然后在 Quest 3 的浏览器中访问 ComfyUI 地址。
WebXR 需要安全上下文，仅在 HTTPS 页面下可用。

运行工作流后，在 `ImageXR VR Viewer` 节点中点击「Web XR」。
透视（AR）模式在头显中通过屏幕下方的眼睛图标切换，偏好会被记住。

常用控制：摇杆前后推近/拉远；抓握拖动屏幕；扳机拖动角点缩放；右 B / 左 Y 键退出。

提示：查看器会请求 Quest 3 的 120 Hz 会话（不支持时回退到默认速率），实际帧率可在控制台日志中查看（session.frameRate；Quest 浏览器默认通常是 72 Hz）。

## 灵感来源与参考项目

- [ComfyUI-SHARP-Gaussian-Stereo](https://github.com/Well-Made/ComfyUI-SHARP-Gaussian-Stereo)（Well-Made）：为本项目的灵感来源与节点设计提供了参考。
- [moonlight-android-xr](https://github.com/Gilleece/moonlight-android-xr)（Gilleece）：面向 OpenXR 头显的 GameStream 客户端，基于深度图渲染逐眼视差，为本项目的视差合成算法提供了参考。

## 许可

本项目及其依赖分别遵循各自许可证；分发或再使用时请逐条确认。

- **depth_pro_2**（Apple ml-depth-pro-2，通过依赖安装于 site-packages）：软件代码与模型权重的许可证随包分发——`LICENSE`（Apple 许可证，软件代码）与 `LICENSE_MODEL`（研究许可，模型权重）均在 site-packages 的 `depth_pro_2-0.1.dist-info/licenses/` 中；权重本身（`models/depth/*.pt`）为研究许可——仅限非商业科学研究，不得用于商业产品或服务，且须保留许可证文本与版权声明。
- **MoGe**（Microsoft，MIT）：`microsoft/MoGe` 与 `EasternJournalist/utils3d-moge`，均为 MIT 许可。MoGe-3 另需 `flex_gemm`（`JeffreyXiang/FlexGEMM`，MIT 许可）与 triton>=3.2。
- **Depth Anything 3**（ByteDance-Seed，Apache 2.0）：`depth-anything-3` 为 Apache License 2.0，须保留 NOTICE。
- **PXDepth**（yuanzhy29/PXDepth）：库本身仓库未提供许可证，本项目**不**随分发包含 PXDepth 库或 PXDepth 模型权重（`models/depth/*.pt`）。**不得**使用或再分发 PXDepth 库与权重而未取得作者授权。

`depth/pxdepth_adapter.py` 是本项目作者针对 PXDepth 写的适配代码（自有版权，可分发），不含 PXDepth 仓库的任何代码；它在运行时通过 `from pxdepth import PXDepth` 调用 PXDepth 库，使用者须自行取得 PXDepth 的授权并安装该库。若未获授权，应停止使用 PXDepth 相关功能。
- **web/vendor/three.module.js**（three.js r170，MIT）：本地 vendor 副本，遵循 Three.js MIT 许可证。
- 本项目自有的代码与本 README 采用 MIT 许可证（见 `LICENSE`），仅适用于本项目作者原创的代码，不包括各第三方依赖、模型权重与第三方 vendor 文件。
