# ComfyUI-ImageXR

单目图像 → 立体视觉（WebXR）。

- `ImageXR_MonoToStereo` 节点：跑单目深度（对接 Apple **Depth Pro 2**，s/b/l/h，微软 **MoGe** v3 vitl/vitg，**Depth Anything 3** mono-large，**PXDepth**），
  由 metric depth 合成校正后的左右眼图像，主输出为 `stereo`（并排左右图），接给
  Viewer 节点；`depth` 为可选输出，按需连接。

## 节点拆分（深度 / 视差）

`ImageXR_MonoToStereo`（融合节点，向后兼容）内部做两件事：深度估计和视差合成。
如果想单独迭代视差参数，可以用两个拆分节点：

- **`ImageXR_MonoToDepth`**（深度估计）：image + model + pixels_mp → `depth`（自定义 socket，度量深度）+ `depth_preview`（彩色预览：热色近、冷色远、黑色无效）。只有这一步会调用深度模型。
- **`ImageXR_DepthToStereo`**（视差合成）：image + depth + mask（可选）+ strength + subject_enhance → `stereo`。改 strength / subject_enhance / mask 只重跑这个节点，不会重新调用深度模型。

融合节点相当于「MonoToDepth → DepthToStereo」一键串联，输出完全一致；新流程建议用拆分节点，融合节点保留作兼容。

## 节点参数

只需手动调 `strength`（默认 0.018，0.007 弱 / 0.010 中 / 0.018 强），决定前景弹出幅度。其余参数按深度自动推导，不再暴露为节点输入。

节点另有 `subject_enhance` 开关（默认开）：主体增强（主体局部拉伸 + frontal 前额凸起）可整体关闭；关闭后立刻跳过这两步，只保留 percentile 归一化 → bilateral → 高斯平滑 → 视差合成。关闭时状态行会显示 `enhance:off`。mask 只影响收敛平面估计与主体增强步骤，开关关闭后 mask 只参与收敛平面估计。

`pixels_mp`（单位：百万像素，默认 2.0）可限制深度估计的工作分辨率：节点会把图片缩到不超过该像素面积的尺寸再交给模型，深度恢复到原分辨率后做视差合成——缩放的图片只用于测深度，立体渲染仍走原分辨率图片；0 表示不缩放。

- `focal_px` —— 焦距由 FOV 模型自动估计（输入图像本身没有相机信息）。
- `convergence` —— 屏幕平面深度（归一化 0=远，1=近）取主体（d>0.5）中位数，屏幕平面穿过主体，背景后退。再应用一个隐藏的固定偏移 `DEPTH_PUSH_BACK=0.15`（归一化深度，不暴露为节点输入）：屏幕平面不动，整张形状（主体+背景）向里推，最近↔最远点之间的相对距离不变。
- **主体局部 stretch** —— 近区域（d > 0.5）的归一化深度梯度铺满 [0.35, 1.0]，并叠加 `t' = 0.5 + (t - 0.5) * 1.40` 增益曲线放大中部斜率（原始全场景拉伸把主体内部差距压成一小块，导致人体呈平板）。
- **Frontal 人像 bump** —— 主体区域上叠加一个以前额/胸前为中心的椭圆高斯凸起（`amp=0.30`），在 stretch 之后、bilateral 之前施加，进一步让 frontal 人像的面部/胸口向观者凸出。
- `max_depth_m` —— 天空/无效像素的远参考，取有限深度的 99% 分位（钳到 1–500m）。

**前景弹出方向**（确认过）：采样 `x_final = u − |off|` 时内容右移，左眼图、右眼图前景均向屏幕中心偏移 —— 正确的弹出方向。
- `ImageXR_VR_Viewer` 节点（**必须的输出节点**）：预览并排的左右眼立体图，把
  `left/right/stereo` 存到 `output/imagexr/latest/`，并提供 **进入/退出 VR** 按钮。
  头显浏览器直接打开 ComfyUI 页面，点按钮就在当前页内拉起 WebXR 会话（Three.js
  渲染，本地 vendor 无运行时联网），XR 合成器接管整屏，把左右眼图像贴到按图片
  宽高比缩放、位于头位前方 1.5m 处的虚拟屏幕上。每个手柄显示一条延伸
  到屏幕墙面的激光射线 + 圆点光标（注视点按模式只有中心圆点），射线打中按钮时变红。
- **透视开关在 VR 场景内**（不在节点上）：屏幕下方两个白色 PNG 图标（圆形毛玻璃底板）——眼睛 = 切换
  透视、叉 = 退出 VR，射线打中并扣扳机即触发——`immersive-ar`（Quest 3 彩色透视，
  清透明背景，立体屏悬浮在真实环境中）↔ `immersive-vr`（黑底全屏），偏好会被记住。
  右侧叉图标结束会话回到 ComfyUI，Meta 菜单键同样可直接退出。

## 主体遮罩与透明背景

`ImageXR Mono To Stereo` 支持两条主体输入路径，分别解决两件事：

- **人物更立体（mask，RGB 输出）**：连上 `mask` 输入（如 `LoadImageMask` 的 channel=A），
  深度的主体拉伸、前额凸起与收敛平面估计只在主体区域
  内进行（而不是整图/阈值启发式）——主体的内部深度梯度得到充分铺开，人脸/胸口等放大处更立体，
  而背景的 percentile 归一化仍在整图上进行，保留其自身的深度梯度，
  主体 disparity 约比全图统计强 30%+；输出保持 **RGB，背景保留**。
- **透明背景（RGBA 输入）**：直接传入透明背景的 RGBA 图像，stereo 输出为 RGBA，
  左右眼 `left.png` / `right.png` 也是 RGBA —— 在开启透视模式时主体悬浮在真实环境中。
  若 mask 与 RGBA 源图同时连上，mask 优先用于深度统计，输出不带 Alpha（RGB）。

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
| PXDepth Large | `pxdepth-*.pt` | 2.7 GB | 需 `pxdepth` + `utils3d` |

缺失时节点报 `FileNotFoundError` 并指明 `models/depth` 路径。

**DA3Mono-Large 依赖**（Apache 2.0）：
```bash
pip install --no-deps "git+https://github.com/ByteDance-Seed/depth-anything-3.git"
```
需求 torch/torchvision、einops、omegaconf、addict、imageio、tqdm、safetensors、opencv。DA3 没有相机头，节点 focal 自动估计不可用。

**PXDepth 依赖**（仓库未附 LICENSE，使用前请自行确认许可）：
```bash
pip install --no-deps "git+https://github.com/yuanzhy29/PXDepth.git"
pip install --no-deps "git+https://github.com/EasternJournalist/utils3d.git@3fab839f0be9931dac7c8488eb0e1600c236e183"
```
需求 torch/einops/numpy；默认进 `models/depth/pxdepth-*.pt`。PXDepth 输出的是相对（affine-invariant）深度，不是度量，节点 focal 自动估计不可用。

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
点 `ImageXR_VR_Viewer` 节点上的「进入/退出 VR」。虚拟屏幕距离固定为 1.5 m
（作为摇杆前后移动的基线）；透视（AR）在 VR 场景内用屏幕下方眼睛图标按钮切换。
虚拟屏幕按「人像等值」恒定高度 1.89 m（人像 1.7m 站 1.5m 处，画面人物占高 90%），屏幕宽 = 1.89 m × 实际图像的宽高比，随图像自动换算；完全没有匹配的比例时直接按实际比值计算。WebXR 参考空间为 local-floor（会话起始地面为原点，y=0 即地面）：横图屏幕按「图片从顶往下 1/4 处对齐头显高度」放置（屏幕中心下移 1.89/4 ≈ 0.47m，按钮在屏幕下方）；竖图把图片底边对齐地面（屏幕中心位于 screenH/2，按钮移至图片上方避免压在地面下）。
**背景为 360° 黑底壳**：一个 12m 半径的球壳（BackSide）跟随头部位置，不管转向哪里
都被覆盖——**非透视模式**全黑实底（不透明）；**透视模式**改为半透明黑底遮罩
（约 65% 浓度），环境依旧可见但调暗，与屏幕的软淡出效果配合。屏幕边缘软淡出（圆角渐变）在透视与非透视模式下都开启。屏幕/按钮固定在 local-floor 参考空间——头部转动/移动不改变屏幕的
世界位置；AR 模式（Quest 3）下屏幕额外通过 XR Anchors 钉在现实世界（首帧创建锚点、
每帧跟随锚点，即使原点漂移也不晃动）；锚点创建失败/VR 模式退回静态放置。

**Quest 3 手柄左摇杆**（xr-standard `axes[3]`，前推为负）：屏幕朝你前进/后退（双手柄取和，死区 0.12，
约 1.6 m/s，距离钳制在 0.5–8.0 m），按钮与光标同步跟随；扳机/注视点按射线打中按钮才触发。
**抓握键（grip / squeeze）**：按住抓握键时，射线与屏幕的交点作为抓点，移动手柄拖动整块屏幕
（平面内 x/y 平移，限位 ±1.2 m × ±0.9 m），松开即停，左摇杆前后移动与抓握拖动可叠加。
**四角缩放**：屏幕四角默认不显示把手，射线指过去时把手才出现（白色圆角直角 L 形线，白色放大）；
按住**扳机键**（xr-standard `buttons[0]`，trigger）拖角缩放——以图片中心为轴缩放，无论从哪个角点触发，
图片中心固定、四周向外或向内变化（钳制 0.3×~2.5×，且不能超过不压住按钮的上限），抓点等比缩放，按钮保持原始大小/位置；松开即停；
未命中角点时扳机无缩放。屏幕按图像实际宽高比自动换算尺寸（高度恒定 1.89m + 1.5m 距离）。
**B 键 / Y 键**（右手 B / 左手 Y）：按下即退出 WebXR（沿边沿触发防连发）。

## 依赖

无新增：`torch`、`timm>=1.0.27`（FOV 估计器用 DINOv3 ViT-S）、`huggingface_hub`（仅类型混入，不联网）。WebXR 渲染用 `web/vendor/three.module.js`（three r170 本地 vendor 副本，MIT，运行时不联网）。

`depth_pro_2/` 为 Apple `ml-depth-pro-2` 的裁剪 vendored 副本（去掉 CLI/av/pillow_heif），
许可证见 `depth_pro_2/LICENSE`、`depth_pro_2/LICENSE_MODEL`。
