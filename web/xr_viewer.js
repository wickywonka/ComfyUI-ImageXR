/**
 * ImageXR — 在当前页面（ComfyUI 主 UI）内拉起 WebXR 会话，
 * 把最新左右眼图像贴到虚拟屏幕上。immersive 会话期间 XR 合成器接管整屏，
 * 会话结束后自动回到 ComfyUI 界面，无需独立 viewer 页面。
 *
 * 渲染走 Three.js（vendor/three.module.js，本地文件无运行时联网）：
 * 会话建立、XRWebGLLayer、每视角投影矩阵、foveation 都由 three 的 WebXRManager 处理。
 *
 * - 会话始终以 immersive-ar 建立（设备支持时，背景由一个 360° 黑色球壳实现：
 *   不透明模式遮住 360° 视野，透视模式以半透明黑底遮罩罩出环境——three.js 在
 *   alpha-blend AR 下会强制清透明，setClearColor 无法关闭透视）：
 *   「切换透视」切换背景壳透明度、透明度与按钮文案，无需退出/重进会话；
 *   设备不支持 immersive-ar 时退化为 immersive-vr，透视开关置灰提示。
 * - 参考空间用 local-floor（会话起始地面为原点，y=0 即地面），设备不支持时回退 local，屏幕为空间锁定：固定在参考空间
 *   后放置的虚拟屏幕，不跟随头部运动——头部转动/移动不改变屏幕的世界位置。
 *   横图屏幕按「图片 1/4 处（从顶往下）对齐头显高度」定位；竖图图片底边对齐地面（y=0），按钮移至图片上方。
 *   AR 模式下通过 XR Anchors 进一步钉住屏幕：锚点始终固定在现实世界，即使
 *   系统参考空间原点漂移/重定位，屏幕也不会随之晃动；VR 模式退回到静态放置。
 * - 左眼图给左眼、右眼图给右眼：three 在 XR 下对每个 view 各渲染一次场景，
 *   material.onBeforeRender 收到的 camera 就是当前 view 相机，据此换纹理。
 * - 屏幕边缘做软淡出（shader 世界空间圆角矩形 fade，透视与非透视模式都开）：边缘透明渐变，
 *   让图片内容融入背景而非矩形卡片；淡出宽度为世界空间常量，不随缩放变化。
 * - 立体节点可附带 geometry.json 显示契约：平面按 W*D/f 设置，摇杆改为等比推拉
 *   （距离与尺寸同比缩放，角尺寸和解码深度不变）；没有契约时保持旧的固定屏幕尺寸。
 *   左上角显示 route / D / f / 图像 FOV，首帧后补上头显 IPD/FOV；IPD 与基线差
 *   超过 5 mm 时控制台告警并在状态牌上标记。
 * - 每个手柄一条激光射线延伸到按钮墙面，端点带圆点光标；射线打中任一按钮
 *   时光标与射线变红。注视点按（gaze）模式只显示中心圆点。
 * - 两个按钮：白色 PNG 图标（左：眼睛 = 切换透视；右：叉 = 退出 VR）。横图放屏幕下方，竖图放图片上方。
 *   手柄扳机或注视点按
 *   （select）射线打中即触发；头显 Meta 菜单键同样可以直接结束会话。
 *   按钮平时压暗（40% 透明度），射线指上去时平滑淡入全亮；每个按钮下有圆形毛玻璃底板。
 * - 左摇杆（xr-standard axes[3] = thumbstick Y，前推为负）前后推屏幕：双手柄取和，屏幕朝头部前移/后退，
 *   距离钳制在 [0.5, 8.0] 米（相对 1.0m 的固定默认距离），按钮/光标同步跟随。
 * - 抓握键（xr-standard buttons[1]，squeeze）按住时：射线与屏幕墙面的交点作为抓点，
 *   手部跟随抓点拖动屏幕（平面内 x/y 平移，限位 1.2m × 0.9m），松开即停。
 * - 右下角缩放把手：扳机键（xr-standard buttons[0]，trigger）按住 + 射线指向右下角时，
 *   以**图片中心**为轴缩放（图片中心固定、四周向外或向内变化，钳制 0.3×–2.5×，且不能超过不压住按钮的上限）；
 *   缩放时抓点大小固定不变、位置跟随右下角，按钮保持原始大小/位置。未命中右下角时扳机无缩放。
 *   把手为右下角一个白色发光点，发光由中心亮向边缘暗渐变，悬停时放大。
 * - xr-standard buttons[5]（Quest 右手 B / 左手 Y）按下即退出 WebXR，沿边沿触发防连发。
 * - 不加载控制器 3D 模型（XRControllerModelFactory 需运行时从 CDN 拉资产，
 *   违反无联网原则），线框射线已足够瞄准。
 */
import * as THREE from "./vendor/three.module.js";
import { loadAppLocale, pick } from "./i18n.js";

let active = null;

let preferredPassthrough = false;   // 记住用户上次的透视偏好，节点按钮重进时沿用

// 虚拟屏幕按「人像等值」恒定高度：人像 1.7m 站 1.0m 处，画面人物占高 90%，再降 40%。
// 屏幕定位（横图）：图片从顶往下 1/4 处对齐头显高度（屏幕中心下移 screenH/4）。
// 屏幕定位（竖图）：图片底边对齐 XR 空间地面（local-floor 中地面即 y=0），
// 屏幕中心位于 screenH/2，按钮改在图片上方（下方已是地面）。
// → 屏幕高 = 1.7 / 0.9 × 0.6 ≈ 1.13m。竖图（aspect<1）高度固定 1.13m，
// 横图宽度封顶 1.6m，高度按图像比例自动缩小。
// 换算表：2:3(竖)≈0.75×1.13m、3:2(横,封顶)≈1.60×1.07m、3:4(竖)≈0.85×1.13m、
// 4:3(横)≈1.51×1.13m、9:16(竖)≈0.64×1.13m、16:9(横,封顶)≈1.60×0.90m、
// 1:1≈1.13×1.13m、21:9(横,封顶)≈1.60×0.69m、9:21(竖)≈0.48×1.13m。
const FRAME_H_M = 1.13;
const LANDSCAPE_MAX_W_M = 1.6;
const BTN = { w: 0.16, h: 0.16, gap: 0.18, pairGap: 0.06 };
const MOVE_MIN_M = 0.5, MOVE_MAX_M = 8.0, MOVE_SPEED = 1.6, MOVE_DEADZONE = 0.12;
const DRAG_LIMIT_X = 1.2, DRAG_LIMIT_Y = 0.9;
const CORNERS = [
  { dirX: 1, dirY: -1 },   // 仅右下角
];
const CORNER_HIT_DIST = 0.25;
const HANDLE_SIZE = 0.04;      // 发光点平面边长（米）
const HANDLE_OFFSET_M = 0.05;   // 发光点中心离右下角的外偏距离（米）
const COLOR_IDLE = 0xffffff;
const COLOR_HIT = 0xff4444;

export function getPreferredPassthrough() {
  return preferredPassthrough;
}

export function closeActiveXR() {
  if (active) active.close();
}

/**
 * 进入立体 VR。必须在用户手势（按钮点击）内调用。
 * @param {object} opts
 * @param {string} opts.left  左眼图 URL
 * @param {string} opts.right 右眼图 URL
 * @param {number} [opts.distance] 屏幕距离（米，默认 1.0）
 * @param {boolean} [opts.passthrough] 透视模式（immersive-ar）
 * @param {Function} [opts.onEnd] 会话结束回调
 * @returns {Promise<{close: () => Promise<void>}>}
 */
export async function enterImageXR({ left, right, geometry, distance = 1.0, passthrough = false, onEnd }) {
  await loadAppLocale();
  if (active) await active.close();
  if (!("xr" in navigator)) throw new Error(pick("此浏览器不支持 WebXR", "This browser does not support WebXR"));

  const arSupported = await navigator.xr.isSessionSupported("immersive-ar");
  const vrSupported = await navigator.xr.isSessionSupported("immersive-vr");
  if (!arSupported && !vrSupported) {
    throw new Error(pick("设备不支持 immersive-ar / immersive-vr 会话", "This device does not support immersive-ar / immersive-vr sessions"));
  }
  const mode = arSupported ? "immersive-ar" : "immersive-vr";
  if (passthrough && !arSupported) passthrough = false;
  preferredPassthrough = !!passthrough;

  const [texL, texR] = await Promise.all([loadTexture(left), loadTexture(right)]);

  // Display contract saved next to the eye images by ImageXR_VR_Viewer.
  // When present, the plane is sized as W*D/f so the baked disparity decodes
  // at the intended scale; without it the old fixed frame is used.
  let contract = null;
  if (geometry) {
    try {
      const resp = await fetch(geometry, { cache: "no-store" });
      if (resp.ok) contract = await resp.json();
    } catch (e) {
      console.warn("[ImageXR] geometry unavailable:", e);
    }
  }
  const calibrated = !!(contract && contract.focal_px > 0 && contract.distance_m > 0);
  const baseDistance = calibrated ? contract.distance_m : distance;

  const btnIconUrl = (name) => new URL(`icons/${name}`, import.meta.url).href;
  const [eyeTex, closeTex, discTex] = await Promise.all([
    loadTexture(btnIconUrl("eye.png")),
    loadTexture(btnIconUrl("close.png")),
    loadTexture(btnIconUrl("disc.png")),
  ]);
  const aspect = texL.image.width / texL.image.height;
  const isPortrait = aspect < 1;
  let screenH, screenW;
  if (calibrated) {
    // Pinhole display geometry: the image subtends the angle it was
    // synthesized for, so the plane must be W*D/f by H*D/f.
    screenW = texL.image.width * baseDistance / contract.focal_px;
    screenH = texL.image.height * baseDistance / contract.focal_px;
  } else {
    screenH = FRAME_H_M;
    screenW = screenH * aspect;
    if (!isPortrait && screenW > LANDSCAPE_MAX_W_M) {
      screenW = LANDSCAPE_MAX_W_M;
      screenH = screenW / aspect;
    }
  }

  // Image angular size is fixed by focal and pixel size; the plane distance
  // cancels out because screenW/H scale with it. Prefer the contract value so
  // the node and the viewer cannot drift apart.
  const imageFovH = contract?.fov_h_deg ??
    (2 * Math.atan(screenW / (2 * baseDistance)) * 180 / Math.PI);
  const imageFovV = contract?.fov_v_deg ??
    (2 * Math.atan(screenH / (2 * baseDistance)) * 180 / Math.PI);
  console.log(
    `[ImageXR] image FOV ${imageFovH.toFixed(1)}° x ${imageFovV.toFixed(1)}°`
    + ` · plane ${baseDistance.toFixed(2)}m`
    + (contract?.focal_px ? ` · f ${contract.focal_px.toFixed(1)}px` : " · legacy")
  );

  // 透视（immersive-ar）要求 canvas 透明且可见（display:none 会让 Quest 浏览器
  // 不合成 passthrough 层）。XR 期间头显显示的是 XR 层而非页面，透明 canvas 无副作用。
  let renderer = null;
  let canvas = null;
  try {
    canvas = document.createElement("canvas");
    canvas.style.cssText = "position:fixed;inset:0;background:transparent;pointer-events:none;";
    document.body.appendChild(canvas);
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });

  // 透视模式必须清透明，否则挡住 passthrough 环境。
  renderer.setClearColor(0x000000, passthrough ? 0 : 1);
  renderer.xr.enabled = true;
  // 禁止边缘分辨率降低（foveated rendering）：three 默认 foveation=1.0（最大）。
  renderer.xr.setFoveation(0);
  // 提高 eye buffer 分辨率：默认渲染 scale 1.0 = Quest 3 每眼 1680x1760；
  // 物理分辨率 2064x2208 对应约 1.23-1.25。这里用 1.55 使 eye buffer 达到
  // 物理分辨率的 1.25 倍：1680x1760 x 1.55 ≈ 2604x2728（即 2064x2208 x 1.25）。
  renderer.xr.setFramebufferScaleFactor(1.55);

  // AR 模式下尝试启用 anchors：屏幕由锚定点钉在现实世界，跟着锚定点
  // 而不是原点重锚定的漂移。设备不支持时 session 照常建立，退回静态 placement。
  // Quest 3 支持最高 120Hz 会话；Quest 浏览器默认以 72Hz 建会话，先尝试请求 120Hz，
  // 设备不支持时回退到默认速率（实际生效帧率以 session.frameRate 为准）。
  let session;
  try {
    session = await navigator.xr.requestSession(mode, {
      optionalFeatures: ["anchors"],
      frameRate: 120,
    });
  } catch (e) {
    session = await navigator.xr.requestSession(mode, { optionalFeatures: ["anchors"] });
  }
  console.log(`[ImageXR] mode=${session.mode} frameRate=${session.frameRate}`);

  // 探测设备支持的参考空间：local-floor 失败时回退到 local（y=0 为会话起点，非地面，
  // 竖图底边贴地面的定位退化为横图式的头显高度定位）。
  let refSpaceType = "local-floor";
  try {
    await session.requestReferenceSpace("local-floor");
  } catch (e) {
    refSpaceType = "local";
    console.warn("[ImageXR] " + pick("设备不支持 local-floor，回退到 local 参考空间。", "Device does not support local-floor, falling back to local reference space."));
  }
  renderer.xr.setReferenceSpaceType(refSpaceType);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(70, 1, 0.05, 100);
  scene.add(camera);

  // 屏幕/按钮/背景板挂在同一 group 下，摇杆前进后退时整体平移 z。
  const screenGroup = new THREE.Group();
  scene.add(screenGroup);

  // 透视模式切换的关键：three.js 在 alpha-blend AR 会话下会强制把图层清成
  // (0,0,0,0)，完全忽略 renderer.setClearColor 的透明度，于是"切回黑底"
  // 靠改变清空透明度永远不可能生效。正确做法是用一个 3D 背景壳
  // 覆盖环境：不透明（黑底）模式不透明 360° 遮住环境；透视模式半透明黑底
  // 把环境调暗成遮罩。不挂在 screenGroup 下，避免随屏幕平移错位；
  // 每帧跟随头部位置，保证无论用户走到哪都包住视野 360°。
  const backdrop = new THREE.Mesh(
    new THREE.SphereGeometry(12, 32, 16),
    new THREE.MeshBasicMaterial({ color: 0x000000, side: THREE.BackSide, transparent: false })
  );
  backdrop.renderOrder = -1;
  scene.add(backdrop);

  const TRANSPARENT_MASK_DEGREE = 0.65;   // 透视模式半透明遮罩的不透明度
  const applyBackdrop = (passthrough) => {
    backdrop.visible = true;
    if (passthrough) {
      backdrop.material.transparent = true;
      backdrop.material.opacity = TRANSPARENT_MASK_DEGREE;   // 半透明黑底，罩出环境
    } else {
      backdrop.material.transparent = false;
      backdrop.material.opacity = 1;
    }
    backdrop.material.needsUpdate = true;
  };

  // 把屏幕边缘做软淡出（圆角矩形 + 世界空间常宽渐变），让图片内容融入背景而非矩形卡片。
  // 淡出宽度按屏幕世界尺寸常量计算（不随缩放变宽），否则缩放放大时边角会铺出一大片透明区域。
  // 在 fragment 里用圆角矩形的径向距离做平滑步进，alpha 再乘进颜色。
  const FADE_WORLD_M = Math.min(screenW, screenH) * 0.08;
  const screenFade = { value: 1 };   // 当前缩放倍率，供世界空间淡出的平面尺寸换算
  const screenMat = new THREE.MeshBasicMaterial({ map: texL, transparent: true });
  screenMat.onBeforeCompile = (shader) => {
    shader.uniforms.uScale = screenFade;
    shader.fragmentShader = "uniform float uScale;\n" + shader.fragmentShader.replace(
      "#include <map_fragment>",
      `#include <map_fragment>
       {
         float planeW = ${screenW.toFixed(4)} * uScale;
         float planeH = ${screenH.toFixed(4)} * uScale;
         vec2 halfSize = vec2(planeW, planeH) * 0.5;
         vec2 wx = (vMapUv - 0.5) * vec2(planeW, planeH);
         vec2 a = abs(wx) - (halfSize - vec2(${FADE_WORLD_M.toFixed(4)}));
         float dist = length(max(a, vec2(0.0))) + min(max(a.x, a.y), 0.0) - ${FADE_WORLD_M.toFixed(4)};
         float t = clamp(-dist / ${FADE_WORLD_M.toFixed(4)}, 0.0, 1.0);
         t = t * t * (3.0 - 2.0 * t);
         diffuseColor.a *= t;
       }`
    );
  };

  applyBackdrop(passthrough);
  const _headRight = new THREE.Vector3();
  const _off = new THREE.Vector3();
  screenMat.onBeforeRender = (xrRenderer, _scene, viewCamera) => {
    if (!xrRenderer.xr.isPresenting) return;
    const head = xrRenderer.xr.getCamera();
    _headRight.set(1, 0, 0).applyQuaternion(head.quaternion);
    _off.copy(viewCamera.position).sub(head.position);
    screenMat.map = _off.dot(_headRight) >= 0 ? texR : texL;
  };
  const screen = new THREE.Mesh(new THREE.PlaneGeometry(screenW, screenH), screenMat);
  screen.position.set(0, 0, 0);
  screenGroup.add(screen);

  // Calibration status at the top-left of the image: plane/focal/FOV first,
  // then the headset IPD/FOV once the first XR frame has updated the eyes.
  let statusLabel = null;
  const statusLines = [];
  if (calibrated) {
    const labelW = Math.min(screenW * 0.7, 1.0);
    const labelH = labelW * 0.5;
    statusLabel = makeStatusLabel(labelW, labelH);
    statusLabel.mesh.position.set(
      -screenW / 2 + labelW / 2 + 0.02,
      screenH / 2 - labelH / 2 - 0.02,
      0.01,
    );
    screenGroup.add(statusLabel.mesh);
    statusLines.push(`route ${contract.route ?? "calibrated"}`);
    statusLines.push(`plane ${baseDistance.toFixed(2)}m · f ${contract.focal_px.toFixed(0)}px`);
    statusLines.push(`image ${imageFovH.toFixed(1)}° x ${imageFovV.toFixed(1)}°`);
    statusLines.push(`baseline ${Number(contract.baseline_mm ?? 0).toFixed(1)}mm`);
    statusLabel.setLines(statusLines);
  }

  // 右下角缩放把手：扳机键（buttons[0] = trigger）按住 + 指向右下角 → 以图片中心为轴缩放整张图片。
  // 把手为白色发光点，中心略微外偏贴近右下角（发光由中心亮向边缘暗渐变）。
  const dotTex = makeGlowDotTexture();
  const cornerHandles = CORNERS.map((c) => {
    const mesh = new THREE.Mesh(
      new THREE.PlaneGeometry(HANDLE_SIZE, HANDLE_SIZE),
      new THREE.MeshBasicMaterial({ map: dotTex, transparent: true, depthWrite: false, side: THREE.DoubleSide })
    );
    mesh.position.set(c.dirX * (screenW / 2 + HANDLE_OFFSET_M), c.dirY * (screenH / 2 + HANDLE_OFFSET_M), 0.02);
    mesh.visible = false;
    screenGroup.add(mesh);
    return { mesh, dirX: c.dirX, dirY: c.dirY };
  });

  // 两个按钮：切换透视（左，眼睛图标）+ 退出 VR（右，叉图标），按钮保持原始大小/位置。
  // 横图放在屏幕下方；竖图图片底边贴地面，按钮放在图片上方。
  const btnY = (isPortrait ? 1 : -1) * (screenH / 2 + BTN.gap + BTN.h / 2);
  // 图片边不得压住按钮：scale < 1 + 2*(gap - 安全边距)/screenH
  const maxScale = 1 + 2 * (BTN.gap - 0.02) / screenH;
  const exitX = BTN.w / 2 + BTN.pairGap / 2;
  const toggleX = -exitX;

  // 圆形毛玻璃底板：半透明白色渐变盘片，柔化边缘；图标放在盘片稍前
  const discGeo = new THREE.PlaneGeometry(BTN.w * 1.45, BTN.h * 1.45);
  const makeDisc = (x) => {
    const discMat = new THREE.MeshBasicMaterial({ map: discTex, transparent: true, opacity: 0.4, depthWrite: false });
    const disc = new THREE.Mesh(discGeo, discMat);
    disc.position.set(x, btnY, -0.004);
    disc.renderOrder = 10;
    screenGroup.add(disc);
    return discMat;
  };
  const makeIcon = (tex, x) => {
    const iconMat = new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0.4, depthWrite: false });
    const icon = new THREE.Mesh(new THREE.PlaneGeometry(BTN.w, BTN.h), iconMat);
    icon.position.set(x, btnY, 0);
    icon.renderOrder = 11;
    screenGroup.add(icon);
    return iconMat;
  };

  const exitDiscMat = makeDisc(exitX);
  const exitMat = makeIcon(closeTex, exitX);
  const toggleDiscMat = makeDisc(toggleX);
  const toggleMat = makeIcon(eyeTex, toggleX);
  if (!arSupported) toggleMat.color.setHex(0x666666);


  // 控制器射线 + 墙面光标
  const rayGeo = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 0, -1),
  ]);
  const cursorGeo = new THREE.SphereGeometry(0.02, 12, 8);
  const controllers = [];
  for (let i = 0; i < 2; i++) {
    const controller = renderer.xr.getController(i);
    const ray = new THREE.Line(rayGeo, new THREE.LineBasicMaterial({
      color: COLOR_IDLE, transparent: true, opacity: 0.85,
    }));
    const cursor = new THREE.Mesh(cursorGeo, new THREE.MeshBasicMaterial({ color: COLOR_IDLE }));
    ray.visible = false;
    cursor.visible = false;
    controller.add(ray);
    controller.add(cursor);
    controller.addEventListener("connected", (e) => {
      controller.userData.inputSource = e.data;
      controller.userData.gaze = e.data.targetRayMode === "gaze";
    });
    controller.addEventListener("disconnected", () => {
      delete controller.userData.inputSource;
      delete controller.userData.gaze;
      ray.visible = false;
      cursor.visible = false;
    });
    scene.add(controller);
    controllers.push({ controller, ray, cursor });
  }

  const state = {
    session, renderer, scene, canvas, texL, texR,
    distance: baseDistance, arSupported,
    passthrough,
    worldAnchor: null,
    running: true, onEnd,
  };
  active = state;

  session.addEventListener("end", () => {
    const endCb = state.onEnd;
    cleanup(state);
    if (endCb) endCb();
  });

  let pendingSelect = null;
  session.addEventListener("select", (e) => { pendingSelect = e.inputSource; });

  await renderer.xr.setSession(session);

  // 诊断：AR 透视依赖 environmentBlendMode=alpha-blend。若是 opaque，头显合成器
  // 会把渲染层当不透明黑底，代码侧无法补救 —— 需要查头显系统透视设置。
  const blend = session.environmentBlendMode;
  console.log(`[ImageXR] mode=${session.mode} environmentBlendMode=${blend}`);
  if (passthrough && blend !== "alpha-blend" && blend !== "additive") {
    console.warn("[ImageXR] " + pick("请求了透视但 environmentBlendMode=" + blend + "，see-through 无法生效。请检查头显系统设置里的透视/passthrough 开关。",
      "Perspective requested but environmentBlendMode=" + blend + ", so see-through cannot work. Check the passthrough / perspective switch in the headset system settings."));
  }

  function togglePassthrough() {
    if (!state.arSupported) {
      console.warn("[ImageXR] " + pick("设备不支持 immersive-ar，无法切换透视。", "Device does not support immersive-ar, cannot toggle perspective."));
      return;
    }
    state.passthrough = !state.passthrough;
    preferredPassthrough = state.passthrough;
    applyBackdrop(state.passthrough);
    renderer.setClearColor(0x000000, state.passthrough ? 0 : 1);
    if (state.passthrough) {
      const blend2 = session.environmentBlendMode;
      console.log("[ImageXR] " + pick("透视开启", "perspective on") + " environmentBlendMode=" + blend2);
      if (blend2 !== "alpha-blend" && blend2 !== "additive") {
        console.warn("[ImageXR] " + pick("environmentBlendMode=" + blend2 + "，see-through 无法生效。请检查头显系统设置里的透视/passthrough 开关。",
          "see-through cannot work with environmentBlendMode=" + blend2 + ". Check the passthrough / perspective switch in the headset system settings."));
      }
    }
  }

  const refSpace = () => renderer.xr.getReferenceSpace();

  // One-shot headset metrics: IPD from the per-eye camera positions, FOV from
  // the per-eye projection matrix. Logged and shown on the status label.
  const reportXrMetrics = () => {
    const xrCam = renderer.xr.getCamera();
    const eyes = xrCam.cameras || [];
    let ipdMm = 0;
    if (eyes.length >= 2) {
      const a = new THREE.Vector3();
      const b = new THREE.Vector3();
      eyes[0].getWorldPosition(a);
      eyes[1].getWorldPosition(b);
      ipdMm = a.distanceTo(b) * 1000;
    }
    let headsetFovH = 0;
    let headsetFovV = 0;
    if (eyes.length >= 1) {
      const p = eyes[0].projectionMatrix.elements;
      if (p[0] > 1e-6 && p[5] > 1e-6) {
        const l = (p[8] - 1) / p[0];
        const r = (p[8] + 1) / p[0];
        const bottom = (p[9] - 1) / p[5];
        const top = (p[9] + 1) / p[5];
        headsetFovH = (Math.atan(r) - Math.atan(l)) * 180 / Math.PI;
        headsetFovV = (Math.atan(top) - Math.atan(bottom)) * 180 / Math.PI;
      }
    }
    const baselineMm = Number(contract?.baseline_mm ?? 0);
    const mismatch = baselineMm > 0 && ipdMm > 0 ? Math.abs(ipdMm - baselineMm) : 0;
    console.log(
      `[ImageXR] ipd ${ipdMm > 0 ? ipdMm.toFixed(1) : "n/a"}mm`
      + ` · headset FOV ${headsetFovH.toFixed(1)}° x ${headsetFovV.toFixed(1)}°`
    );
    if (mismatch > 5) {
      console.warn(
        `[ImageXR] headset IPD ${ipdMm.toFixed(1)}mm differs from synthesis baseline `
        + `${baselineMm.toFixed(1)}mm; depth scale is off by ${(ipdMm / baselineMm).toFixed(3)}x. `
        + `Re-synthesize with stereo_baseline_mm set to the headset IPD.`
      );
    }
    if (statusLabel) {
      statusLines.push(ipdMm > 0
        ? `ipd ${ipdMm.toFixed(1)}mm${mismatch > 5 ? " (baseline mismatch)" : ""}`
        : "ipd n/a");
      if (headsetFovH > 0) {
        statusLines.push(`headset ${headsetFovH.toFixed(1)}° x ${headsetFovV.toFixed(1)}°`);
      }
      statusLabel.setLines(statusLines);
    }
  };

  let lastTime = null;
  let metricsChecked = false;
  let moveOffset = 0;   // + 表示朝头部方向前进（距离变近）
  let smoothStick = 0;
  let dragX = 0, dragY = 0;   // 屏幕在空间中的 x/y 偏移（抓握拖动产生）
  let panDragging = false;    // 抓握平移拖动进行中
  let dragAnchor = null;      // 抓点相对屏幕中心的 (x, y)
  let screenScale = 1.0;      // 右下角抓点缩放倍率（1.0 = 默认）
  let dolly = 1.0;            // 标定模式：距离与尺寸的同比倍率
  const dollyMin = calibrated ? Math.max(0.2 / baseDistance, 0.3) : 0.3;
  const dollyMax = calibrated ? Math.min(10.0 / baseDistance, 3.0) : 2.5;
  let resizeCorner = null;    // 扳机缩放命中的右下角点（空 = 未缩放）
  let hoverCornerIdx = -1;
  const exitLatch = [false, false];

  // 临时对象（每帧复用，避免分配）
  const _quat = new THREE.Quaternion();
  const _origin = new THREE.Vector3();
  const _dir = new THREE.Vector3();

  // 世界锚点：AR 模式下钉住屏幕到现实世界（跟随锚点的世界位置）。
  // 设备不支持/失败时退回静态放置，不影响任何已有功能。
  let worldAnchor = null;
  let worldAnchorFailed = false;
  let headY0 = null;   // 首帧捕获的头位高度（local-floor 坐标下），无锚点时用于横图头显高度定位
  const _anchorTmp = { x: 0, y: 0, z: 0 };
  const maybeCreateAnchor = (frame, dist) => {
    if (worldAnchor || worldAnchorFailed || !frame) return;
    if (typeof frame.createAnchor !== 'function') { worldAnchorFailed = true; return; }
    try {
      frame.createAnchor(
        new XRRigidTransform({ x: 0, y: headY0, z: -dist }, { x: 0, y: 0, z: 0, w: 1 }),
        refSpace()
      ).then((a) => { worldAnchor = a; state.worldAnchor = a; })
        .catch(() => { worldAnchorFailed = true; });
    } catch (e) {
      worldAnchorFailed = true;
    }
  };
  const anchorPos = (frame) => {
    if (!worldAnchor) return null;
    let pose;
    try {
      pose = frame.getPose(worldAnchor.anchorSpace, refSpace());
    } catch (e) {
      // 锚点已删除/失效：回退静态放置
      worldAnchor = null;
      return null;
    }
    if (!pose) return null;
    _anchorTmp.x = pose.transform.position.x;
    _anchorTmp.y = pose.transform.position.y;
    _anchorTmp.z = pose.transform.position.z;
    return _anchorTmp;
  };

  renderer.setAnimationLoop((time, frame) => {
    if (!state.running) return;

    // Quest 3 摇杆前后轴（xr-standard axes[3] = thumbstick Y，前推为负）：
    // 两个手柄取和，钳到 [-1, 1]。
    let stick = 0;
    for (const { controller } of controllers) {
      const gp = controller.userData.inputSource && controller.userData.inputSource.gamepad;
      if (gp && gp.axes && gp.axes.length >= 4) {
        stick += THREE.MathUtils.clamp(-gp.axes[3], -1, 1);
      }
    }
    stick = THREE.MathUtils.clamp(stick, -1, 1);
    if (Math.abs(stick) < MOVE_DEADZONE) stick = 0;

    const dt = lastTime === null ? 0.016 : Math.min((time - lastTime) / 1000, 0.1);
    lastTime = time;
    smoothStick += (stick - smoothStick) * Math.min(1, dt * 8);
    if (calibrated) {
      // Geometry-preserving dolly: distance and plane size scale together,
      // so the angular size and the decoded depth stay unchanged.
      dolly = THREE.MathUtils.clamp(
        dolly + smoothStick * MOVE_SPEED * dt / baseDistance, dollyMin, dollyMax);
    } else {
      const minOffset = distance - MOVE_MAX_M;
      const maxOffset = distance - MOVE_MIN_M;
      moveOffset = THREE.MathUtils.clamp(moveOffset + smoothStick * MOVE_SPEED * dt, minOffset, maxOffset);
    }

    // 记录首帧头位高度（参考空间坐标下），无锚点时用于横图头显高度定位
    if (headY0 === null) headY0 = renderer.xr.getCamera().position.y;

    // 创建/查询世界锚点（AR 模式 + 设备支持锚点时）：屏幕按锚点位置放置
    maybeCreateAnchor(frame, baseDistance);
    const anchor = anchorPos(frame);
    const gx = anchor ? anchor.x : 0;
    const gy = anchor ? anchor.y : headY0;
    const viewScale = calibrated ? dolly : screenScale;
    const curD = calibrated ? baseDistance * dolly : distance;
    const curW = screenW * viewScale;
    const curH = screenH * viewScale;
    // 横图：图片 1/4 处（从顶往下）对齐头显高度，屏幕组整体下移 screenH/4；
    // 竖图（仅 local-floor，地面即 y=0）：图片底边对齐地面，屏幕中心位于 screenH/2。
    const groupH = calibrated ? curH : screenH;
    const groupY = (isPortrait && refSpaceType === "local-floor") ? groupH / 2 : gy - groupH / 4;
    const baseZ = anchor ? anchor.z : -baseDistance;
    const planeZ = calibrated ? baseZ + (baseDistance - curD) : baseZ + moveOffset;

    if (calibrated) {
      // Scale the whole group so buttons/handles keep their relative layout.
      screen.scale.set(1, 1, 1);
      screenGroup.scale.setScalar(dolly);
      screenFade.value = dolly;
    } else {
      screen.scale.set(screenScale, screenScale, 1);
      screenGroup.scale.setScalar(1);
      screenFade.value = screenScale;
    }
    hoverCornerIdx = -1;

    // B/Y（xr-standard buttons[5]，右手 B / 左手 Y）按下即退出；沿边沿触发防连发。
    for (let i = 0; i < controllers.length; i++) {
      const src = controllers[i].controller.userData.inputSource;
      const b = src && src.gamepad && src.gamepad.buttons && src.gamepad.buttons[5];
      const pressed = !!b && (b.pressed || (b.value || 0) > 0.5);
      if (pressed && !exitLatch[i]) {
        session.end().catch(() => {});
        return;
      }
      exitLatch[i] = pressed;
    }

    // 某手柄射线与屏幕平面的交点（空间坐标）；射线不朝平面或无姿态时返回 null
    const screenHit = (src) => {
      const pose = frame ? frame.getPose(src.targetRaySpace, refSpace()) : null;
      if (!pose) return null;
      _origin.set(pose.transform.position.x, pose.transform.position.y, pose.transform.position.z);
      _quat.set(
        pose.transform.orientation.x, pose.transform.orientation.y,
        pose.transform.orientation.z, pose.transform.orientation.w,
      );
      _dir.set(0, 0, -1).applyQuaternion(_quat);
      if (_dir.z >= -1e-6) return null;
      const t = (planeZ - _origin.z) / _dir.z;
      if (t <= 0) return null;
      return { x: _origin.x + _dir.x * t, y: _origin.y + _dir.y * t, t };
    };

    let squeezeActive = false;
    let triggerActive = false;
    let toggleHover = false;
    let exitHover = false;

    for (let i = 0; i < controllers.length; i++) {
      const { controller, ray, cursor } = controllers[i];
      const src = controller.userData.inputSource;
      if (!src) {
        ray.visible = false;
        cursor.visible = false;
        continue;
      }
      const hitPoint = screenHit(src);

      const gp = src.gamepad;
      const gripBtn = gp && gp.buttons && gp.buttons[1];
      const triggerBtn = gp && gp.buttons && gp.buttons[0];
      const squeezeOn = !!(gripBtn && (gripBtn.pressed || (gripBtn.value || 0) > 0.3));
      const triggerOn = !!(triggerBtn && (triggerBtn.pressed || (triggerBtn.value || 0) > 0.3));
      if (squeezeOn) squeezeActive = true;
      if (triggerOn) triggerActive = true;

      // 扳机键（buttons[0] = trigger）：命中右下角时按**屏幕中心**轴缩放图片
      // （图片中心固定，四周向外或向内变化）。标定模式下缩放会破坏几何，
      // 因此只保留摇杆的等比推拉。
      if (!calibrated && triggerOn && hitPoint) {
        const localX = hitPoint.x - (dragX + gx);
        const localY = hitPoint.y - (dragY + groupY);
        if (!resizeCorner) {
          let bestCorner = null;
          let bestDist = Infinity;
          for (let j = 0; j < CORNERS.length; j++) {
            const c = CORNERS[j];
            const d = Math.hypot(localX - c.dirX * curW / 2, localY - c.dirY * curH / 2);
            if (d < CORNER_HIT_DIST && d < bestDist) { bestDist = d; bestCorner = j; }
          }
          if (bestCorner !== null) {
            const centerX = dragX + gx, centerY = dragY + groupY;
            resizeCorner = {
              dirX: CORNERS[bestCorner].dirX,
              dirY: CORNERS[bestCorner].dirY,
              centerX, centerY,
              startScale: screenScale,   // 抓握瞬间的缩放倍率（避免缩放后再抓先复位）
              dist0: Math.max(Math.hypot(hitPoint.x - centerX, hitPoint.y - centerY), 1e-3),
            };
          }
        } else {
          const distNow = Math.hypot(hitPoint.x - resizeCorner.centerX, hitPoint.y - resizeCorner.centerY);
          screenScale = THREE.MathUtils.clamp(resizeCorner.startScale * distNow / resizeCorner.dist0, 0.3, Math.min(2.5, maxScale));
        }
      }

      // 抓握键（buttons[1] = squeeze）：平移拖动整张屏幕（不参与抓点缩放）
      if (squeezeOn && hitPoint && !resizeCorner) {
        if (!panDragging) {
          panDragging = true;
          dragAnchor = { x: hitPoint.x - (dragX + gx), y: hitPoint.y - (dragY + groupY) };
        } else {
          dragX = THREE.MathUtils.clamp(hitPoint.x - dragAnchor.x - gx, -DRAG_LIMIT_X, DRAG_LIMIT_X);
          dragY = THREE.MathUtils.clamp(hitPoint.y - dragAnchor.y - groupY, -DRAG_LIMIT_Y, DRAG_LIMIT_Y);
        }
      }

      // 右下角悬停高亮（光标变红 + 发光点变红变大）
      if (!calibrated && hitPoint) {
        const localX2 = hitPoint.x - (dragX + gx);
        const localY2 = hitPoint.y - (dragY + groupY);
        for (let i = 0; i < CORNERS.length; i++) {
          const c = CORNERS[i];
          const d = Math.hypot(localX2 - c.dirX * curW / 2, localY2 - c.dirY * curH / 2);
          if (d < CORNER_HIT_DIST) { hoverCornerIdx = i; break; }
        }
      }

      // 射线延伸到屏幕平面，打中按钮变红
      const btnScale = calibrated ? dolly : 1.0;
      const hitToggle = !!hitPoint && Math.abs(hitPoint.x - (dragX + gx + toggleX * btnScale)) < BTN.w / 2 * 1.25 * btnScale &&
                        Math.abs(hitPoint.y - (dragY + groupY + btnY * btnScale)) < BTN.h / 2 * 1.6 * btnScale;
      const hitExit = !!hitPoint && Math.abs(hitPoint.x - (dragX + gx + exitX * btnScale)) < BTN.w / 2 * 1.25 * btnScale &&
                      Math.abs(hitPoint.y - (dragY + groupY + btnY * btnScale)) < BTN.h / 2 * 1.6 * btnScale;
      toggleHover = toggleHover || hitToggle;
      exitHover = exitHover || hitExit;
      if (hitPoint === null) {
        ray.visible = false;
        cursor.visible = false;
      } else {
        ray.visible = !controller.userData.gaze;
        ray.scale.z = hitPoint.t;
        cursor.visible = true;
        cursor.position.z = -hitPoint.t;
        const hit = hitToggle || hitExit || hoverCornerIdx !== -1;
        const color = hit ? COLOR_HIT : COLOR_IDLE;
        ray.material.color.setHex(color);
        cursor.material.color.setHex(color);
        cursor.scale.setScalar(hit ? 1.8 : 1.0);
      }
    }
    // select（手柄扳机 / 注视点按）→ 射线打按钮 → 切换透视或退出
    if (pendingSelect) {
      const sel = pendingSelect;
      pendingSelect = null;
      const selHit = screenHit(sel);
      if (selHit) {
        const btnScale = calibrated ? dolly : 1.0;
        if (Math.abs(selHit.x - (dragX + gx + toggleX * btnScale)) < BTN.w / 2 * 1.25 * btnScale &&
            Math.abs(selHit.y - (dragY + groupY + btnY * btnScale)) < BTN.h / 2 * 1.6 * btnScale) {
          togglePassthrough();
          return;
        }
        if (Math.abs(selHit.x - (dragX + gx + exitX * btnScale)) < BTN.w / 2 * 1.25 * btnScale &&
            Math.abs(selHit.y - (dragY + groupY + btnY * btnScale)) < BTN.h / 2 * 1.6 * btnScale) {
          session.end().catch(() => {});
          return;
        }
      }
    }

    // 按钮亮度：指针悬停高亮，否则压暗
    const btnTargets = [
      [toggleMat, toggleDiscMat, toggleHover],
      [exitMat, exitDiscMat, exitHover],
    ];
    for (const [iconMat, discMat, hover] of btnTargets) {
      const target = hover ? 1.0 : 0.4;
      const k = Math.min(1, dt * 12);
      iconMat.opacity += (target - iconMat.opacity) * k;
      discMat.opacity += (target * 0.85 - discMat.opacity) * k;   // 盘片略弱于图标
    }

    if (!squeezeActive) {
      panDragging = false;
      dragAnchor = null;
    }
    if (!triggerActive) resizeCorner = null;

    // 发光点默认隐藏，仅当指针悬停在右下角时显示并高亮（悬停时 1.6 倍放大）。
    // 点中心以右下角为基点外偏一小段，始终贴近右下角边缘（高亮放大后向外扩散，不遮挡图片）。
    for (let i = 0; i < cornerHandles.length; i++) {
      const h = cornerHandles[i];
      const active = !calibrated && i === hoverCornerIdx;
      const s = active ? 1.6 : 1.0;   // 点大小固定，不随图片缩放变化（悬停时 1.6 倍）
      h.mesh.visible = active;
      h.mesh.material.color.setHex(0xffffff);   // 抓点始终白色
      h.mesh.position.set(
        h.dirX * (curW / 2 + HANDLE_OFFSET_M),
        h.dirY * (curH / 2 + HANDLE_OFFSET_M),
        0.02);
      h.mesh.scale.set(s, s, 1);
    }

    // 屏幕保持空间锁定：无锚点时固定在 local-floor 参考空间；有锚点时跟随锚点
    screenGroup.position.set(dragX + gx, dragY + groupY, planeZ);
    screenGroup.quaternion.identity();

    // 背景壳跟随头部：无论用户怎么走动，视野始终被 360° 黑底包住
    if (renderer.xr.isPresenting) {
      backdrop.position.copy(renderer.xr.getCamera().position);
    }

    renderer.render(scene, camera);

    if (!metricsChecked && renderer.xr.isPresenting) {
      metricsChecked = true;
      reportXrMetrics();
    }
  });

  return { close: () => session.end().catch(() => {}) };
  } catch (err) {
    if (renderer) renderer.dispose();
    if (canvas) canvas.remove();
    throw err;
  }
}

export function isImageXRActive() {
  return active !== null && active.running;
}

function makeStatusLabel(widthM, heightM) {
  const canvas = document.createElement("canvas");
  canvas.width = 640;
  canvas.height = 320;
  const ctx = canvas.getContext("2d");
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.MeshBasicMaterial({
    map: tex, transparent: true, depthWrite: false,
  });
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(widthM, heightM), mat);
  mesh.renderOrder = 20;
  const setLines = (lines) => {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "rgba(0,0,0,0.6)";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#fff";
    ctx.font = "22px monospace";
    ctx.textBaseline = "top";
    for (let i = 0; i < Math.min(lines.length, 6); i++) {
      ctx.fillText(lines[i], 16, 14 + i * 34);
    }
    tex.needsUpdate = true;
  };
  return { mesh, setLines };
}


function makeGlowDotTexture() {
  // 白色径向发光点：中心亮，向边缘逐渐变暗直至透明。
  const size = 128;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d");
  const grad = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  grad.addColorStop(0.0, "rgba(255,255,255,1.0)");
  grad.addColorStop(0.25, "rgba(255,255,255,0.85)");
  grad.addColorStop(0.55, "rgba(255,255,255,0.35)");
  grad.addColorStop(1.0, "rgba(255,255,255,0.0)");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function cleanup(state) {
  state.running = false;
  const { renderer, scene } = state;
  renderer.setAnimationLoop(null);
  scene.traverse((obj) => {
    if (obj.geometry) obj.geometry.dispose();
    if (obj.material) {
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const mat of mats) {
        if (mat.map) mat.map.dispose();
        mat.dispose();
      }
    }
  });
  if (state.worldAnchor) {
    try { state.worldAnchor.delete(); } catch (e) { /* 已删除 */ }
  }
  state.texL.dispose();
  state.texR.dispose();
  renderer.dispose();
  state.canvas.remove();
  if (active === state) active = null;
}

function loadTexture(src) {
  return new Promise((res, rej) => {
    const img = new Image();
    img.onload = () => {
      const t = new THREE.Texture(img);
      t.colorSpace = THREE.SRGBColorSpace;
      t.needsUpdate = true;
      res(t);
    };
    img.onerror = () => rej(new Error(pick("图像加载失败（先运行一次 ImageXR 节点）: ", "Failed to load image (run the ImageXR node first): ") + src));
    img.src = src;
  });
}
