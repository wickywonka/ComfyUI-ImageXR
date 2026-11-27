# ComfyUI-ImageXR

单目图像 → 立体视觉（WebXR）。

- `ImageXR_MonoToStereo` 节点：跑单目深度（对接 Apple **Depth Pro 2**，s/b/l/h，微软 **MoGe** v3 vitl/vitg，**Depth Anything 3** mono-large），
  由 metric depth 合成校正后的左右眼图像。主输出 `left` / `right` 接给
  Viewer 节点；`stereo`（并排）/ `depth` 为可选输出，按需连接。

## 节点参数

只需手动调 `strength`（默认 0.010，0.007 弱 / 0.010 中 / 0.018 强），决定前景弹出幅度。其余参数按深度自动推导，不再暴露为节点输入：

- `focal_px` —— 焦距由 FOV 模型自动估计（输入图像本身没有相机信息）。
- `convergence` —— 屏幕平面深度（归一化 0=远，1=近）取场景深度的 20% 分位，屏幕落在背景侧，主体明确弹出。
- `max_depth_m` —— 天空/无效像素的远参考，取有限深度的 99% 分位（钳到 1–500m）。

**前景弹出方向**（确认过）：采样 `x_final = u − |off|` 时内容右移，左眼图、右眼图前景均向屏幕中心偏移 —— 正确的弹出方向。
- `ImageXR_VR_Viewer` 节点（**必须的输出节点**）：预览并排的左右眼立体图，把
  `left/right/stereo` 存到 `output/imagexr/latest/`，并提供 **进入/退出 VR** 按钮。
  头显浏览器直接打开 ComfyUI 页面，点按钮就在当前页内拉起 WebXR 会话（Three.js
  渲染，本地 vendor 无运行时联网），XR 合成器接管整屏，把左右眼图像贴到按图片
  宽高比缩放、位于头位前方 `vr_distance_m` 处的虚拟屏幕上。每个手柄显示一条延伸
  到屏幕墙面的激光射线 + 圆点光标（注视点按模式只有中心圆点），射线打中按钮时变红。
- **透视开关在 VR 场景内**（不在节点上）：屏幕下方绿底「进入/退出透视」按钮，
  射线打中并扣扳机即翻转——`immersive-ar`（Quest 3 彩色透视，清透明背景，立体屏
  悬浮在真实环境中）↔ `immersive-vr`（黑底全屏），偏好会被记住。红底「退出 VR」
  按钮结束会话回到 ComfyUI，Meta 菜单键同样可直接退出。

## 深度模型解耦

`depth/base.py` 定义通用接口 `DepthEstimator.predict(image) -> DepthResult
(depth_meters, focallength_px)`；`depth/depth_pro_2_adapter.py` 是第一个实现。
后续接新模型（Depth Anything、Marigold 等）只需新增一个 adapter 并登记到
`depth/__init__.py` 的 `DEPTH_MODELS`，节点层零改动。

## 权重

统一从 `ComfyUI/models/depth/` 加载（注册为标准 ComfyUI 模型文件夹，`folder_paths` 解析 + 路径校验），只读本地、不联网。节点 model 下拉框只列出该目录里实际存在的 Depth Pro 2 权重文件（FOV 文件自动识别、不列入）。把权重 .pt 放进该目录、重启 ComfyUI 即可：

| 模型 | 文件 | 大小 | 备注 |
|---|---|---|---|
| Depth Pro 2 S | `depthpro2-s-*.pt` | 97 MB | 研究许可 |
| Depth Pro 2 B（默认） | `depthpro2-b-*.pt` | 386 MB | 研究许可 |
| Depth Pro 2 L | `depthpro2-l-*.pt` | 1.3 GB | 研究许可 |
| Depth Pro 2 H+ | `depthpro2-h-*.pt` | 3.5 GB | 研究许可 |
| Depth Pro 2 FOV | `depthpro2-fov-*.pt` | 94 MB | 焦距估计辅助 |
| MoGe 3 vitl | `moge-3-vitl-*.pt` | 1.5 GB | 需 `moge` + `flex_gemm` |
| MoGe 3 vitg | `moge-3-vitg-*.pt` | 5.0 GB | 需 `moge` + `flex_gemm` |
| DA3Mono-Large | `da3mono-large-*.safetensors` | 1.3 GB | 需 `depth-anything-3` |

缺失时节点报 `FileNotFoundError` 并指明 `models/depth` 路径。

**DA3Mono-Large 依赖**（Apache 2.0）：
```bash
pip install --no-deps "git+https://github.com/ByteDance-Seed/depth-anything-3.git"
```
需求 torch/torchvision、einops、omegaconf、addict、imageio、tqdm、safetensors、opencv。DA3 没有相机头，节点 focal 自动估计不可用。

**MoGe 依赖**（MIT 许可）：
```bash
pip install --no-deps "git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37"
pip install --no-deps "git+https://github.com/microsoft/MoGe.git"
# MoGe-3（sparse refinement）还需 flex_gemm + triton>=3.2：
pip install --no-deps "flex_gemm @ git+https://github.com/JeffreyXiang/FlexGEMM.git@b2fadb29d41846c7981ade6801ffc689fae119cf"
```
> MoGe-3/v3 不支持无 flex_gemm 的纯 PyTorch 路径（v1/v2 不需要该依赖）。

## VR 端访问

WebXR 需要安全上下文，`http://<局域网IP>:8188` 不行：

```bat
adb reverse tcp:8188 tcp:8188
```

头显浏览器打开 `http://localhost:8188`（ComfyUI 主页面），跑一次工作流后
点 `ImageXR_VR_Viewer` 节点上的「进入/退出 VR」。虚拟屏幕距离用该节点上的
`vr_distance_m` 调整（1.5–8 m）；透视（AR）在 VR 场景内用「进入/退出透视」按钮切换。

## 依赖

无新增：`torch`、`timm>=1.0.27`（FOV 估计器用 DINOv3 ViT-S）、`huggingface_hub`（仅类型混入，不联网）。WebXR 渲染用 `web/vendor/three.module.js`（three r170 本地 vendor 副本，MIT，运行时不联网）。

`depth_pro_2/` 为 Apple `ml-depth-pro-2` 的裁剪 vendored 副本（去掉 CLI/av/pillow_heif），
许可证见 `depth_pro_2/LICENSE`、`depth_pro_2/LICENSE_MODEL`。
