# ComfyUI-ImageXR

本项目实现从单目图像到立体视觉的流程：基于深度估计模型得到度量深度，合成校正后的左右眼图像，并通过 WebXR 在头显中直接查看。整个流程运行于 ComfyUI 环境之中。

## 节点

本自定义节点提供四个节点：

- **ImageXR Mono To Depth**：仅执行深度估计，输出 `depth` 与彩色预览图。只有这一步会调用深度模型。
- **ImageXR Depth To Stereo**：仅执行视差合成，输出 `stereo`。修改 strength、subject_enhance 或 mask 时仅重跑此节点，不会再触发深度模型。
- **ImageXR Mono To Stereo**：上述两步的合并版本，输出与拆分节点一致。建议使用拆分节点。
- **ImageXR VR Viewer**：必需的输出节点。预览并排立体图，将左右眼图像保存至 `output/imagexr/latest/`，并提供「进入/退出 VR」按钮。

## 图像与主体

输入为单张图片（批量输入时取第一张）。

连接 mask（如 `LoadImageMask` 的 channel=A）后，主体拉伸、前额凸起与收敛平面估计均仅在主体区域内进行，背景保留其原始梯度，输出为 RGB。
直接传入 RGBA 图像时，输出为 RGBA；在透视（AR）模式下主体可悬浮于真实环境。
同时连接两者时，以 mask 为准，输出为 RGB。

## 参数

- **model**：深度模型权重。节点仅列出 `models/depth/` 目录中实际存在的文件；不提供默认选项。
- **strength**（默认 0.018）：前景弹出幅度，取值约为 0.007（弱）/ 0.010（中）/ 0.018（强）。
- **subject_enhance**（默认开启）：主体增强，包含局部拉伸与前额凸起两个步骤。关闭后仅保留归一化、双边滤波与高斯平滑。
- **pixels_mp**（默认 2.0，0 表示不缩放）：深度估计阶段的工作分辨率预算，单位为百万像素。图片缩放至该预算后用于测深度，立体渲染仍使用原始尺寸。

其余参数均由系统自动推导，不在节点中暴露：焦距由 FOV 模型估算（若该模型支持），屏幕平面收敛取主体中位数，最大深度取有限深度的 99% 分位。

## 深度模型

权重统一放置在 `ComfyUI/models/depth/` 目录下，为标准 ComfyUI 模型文件夹。节点仅显示目录中实际存在的文件；缺失时节点会报 `FileNotFoundError` 并指明路径。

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
| PXDepth Large | `pxdepth-*.pt` | 2.7 GB | 需 pxdepth + utils3d（相对深度，focal 不可用） |

## 依赖

不提供默认后端，每个后端按需安装，详见 `requirements.txt`（全部注释，请逐行手动执行）。ComfyUI 环境自带的依赖不在文件中列出。

- **Depth Pro 2**：`timm>=1.0.27`、`huggingface_hub`
- **DA3**：`depth-anything-3` + omegaconf、addict、imageio、opencv-python
- **MoGe**：`moge` + `utils3d-moge`；MoGe-3 另需 `flex_gemm` + `triton>=3.2`
- **PXDepth**：`pxdepth` + `utils3d`

## VR 端

WebXR 需要安全上下文，请先执行：

```bat
adb reverse tcp:8188 tcp:8188
```

随后在头显浏览器中打开 `http://localhost:8188`。
运行工作流后，在 `ImageXR VR Viewer` 节点中点击「进入/退出 VR」。
虚拟屏幕固定在头显前 1.5 m，高度按「人像等值」恒定 1.89 m，宽度随图像宽高比自动换算。
透视（AR）模式在头显中通过屏幕下方的眼睛图标切换，偏好会被记住。

常用控制：摇杆前后推近/拉远；抓握拖动屏幕；扳机拖动角点缩放；Meta 菜单键或右 B / 左 Y 键退出。

## 许可

`depth_pro_2/` 是 Apple ml-depth-pro-2 的裁剪 vendored 副本，许可证见其 `LICENSE` 与 `LICENSE_MODEL`（研究许可）。
MoGe 为 MIT 许可，DA3 为 Apache 2.0 许可，PXDepth 仓库未提供许可证，使用前请自行确认。
