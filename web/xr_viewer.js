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
 * - 参考空间用 local（会话起始头位为原点），屏幕为空间锁定：固定在 local 参考空间
 *   后放置的虚拟屏幕，不跟随头部运动——头部转动/移动不改变屏幕的世界位置。
 *   AR 模式下通过 XR Anchors 进一步钉住屏幕：锚点始终固定在现实世界，即使
 *   系统参考空间原点漂移/重定位，屏幕也不会随之晃动；VR 模式退回到静态放置。
 * - 左眼图给左眼、右眼图给右眼：three 在 XR 下对每个 view 各渲染一次场景，
 *   material.onBeforeRender 收到的 camera 就是当前 view 相机，据此换纹理。
 * - 透视模式下屏幕边缘做软淡出（纹理 alpha 烘焙）：边缘透明渐变，让图片内容融入环境
 *   而非矩形卡片。
 * - 每个手柄一条激光射线延伸到按钮墙面，端点带圆点光标；射线打中任一按钮
 *   时光标与射线变红。注视点按（gaze）模式只显示中心圆点。
 * - 屏幕下方两个按钮：绿「切换透视」、红「退出 VR」。手柄扳机或注视点按
 *   （select）射线打中即触发；头显 Meta 菜单键同样可以直接结束会话。
 * - 左摇杆（xr-standard axes[3] = thumbstick Y，前推为负）前后推屏幕：双手柄取和，屏幕朝头部前移/后退，
 *   距离钳制在 [0.5, 8.0] 米（相对节点给定的 vr_distance_m 基线），按钮/光标同步跟随。
 * - 抓握键（xr-standard buttons[1]，squeeze）按住时：射线与屏幕墙面的交点作为抓点，
 *   手部跟随抓点拖动屏幕（平面内 x/y 平移，限位 1.2m × 0.9m），松开即停。
 * - 四角缩放手柄：扳机键（xr-standard buttons[0]，trigger）按住 + 射线指向角点时，
 *   以**图片中心**为轴缩放（无论哪个角点触发，图片中心固定、四周向外或向内变化，钳制 0.3×–2.5×，且不能超过不压住按钮的上限）；
 *   缩放时抓点等比缩放，按钮保持原始大小/位置。未命中角点时扳机无缩放。
 *   把手为白色圆角直角 L 形线，悬停时放大。
 * - xr-standard buttons[5]（Quest 右手 B / 左手 Y）按下即退出 WebXR，沿边沿触发防连发。
 * - 不加载控制器 3D 模型（XRControllerModelFactory 需运行时从 CDN 拉资产，
 *   违反无联网原则），线框射线已足够瞄准。
 */
import * as THREE from "./vendor/three.module.js";

let active = null;
let preferredPassthrough = false;   // 记住用户上次的透视偏好，节点按钮重进时沿用

const SCREEN_W_M = 1.6;          // 虚拟屏幕宽度（从 2.4 缩 33%，配合默认距离 2m 保持视觉大小不变）
const BTN = { w: 0.36, h: 0.12, gap: 0.18, pairGap: 0.06 };
const MOVE_MIN_M = 0.5, MOVE_MAX_M = 8.0, MOVE_SPEED = 1.6, MOVE_DEADZONE = 0.12;
const DRAG_LIMIT_X = 1.2, DRAG_LIMIT_Y = 0.9;
const CORNERS = [
  { dirX: 1, dirY: 1 }, { dirX: -1, dirY: 1 },
  { dirX: 1, dirY: -1 }, { dirX: -1, dirY: -1 },
];
const CORNER_HIT_DIST = 0.25;
const HANDLE_SIZE = 0.14;      // 角点把手平面边长（米）
const COLOR_IDLE = 0xffffff;
const COLOR_HIT = 0xff4444;

function makeSoftEdgedTexture(img) {
  // 透视模式下为图片边缘做软淡出并圆角：按到圆角矩形边界的距离做平滑步进，
  // 边缘 alpha 渐变淡出到 0（区域为最短边的 8%），融入真实环境而不是矩形卡片。
  // 结果直接烘焙进纹理的 alpha 通道，不依赖渲染器的 alphaMap 合成行为。
  const w = img.width, h = img.height;
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  const ctx = c.getContext("2d");
  ctx.drawImage(img, 0, 0, w, h);
  const minSide = Math.min(w, h);
  const fade = Math.max(4, Math.floor(minSide * 0.08));
  const radius = Math.max(8, Math.floor(minSide * 0.08));
  const cx = (w - 1) / 2, cy = (h - 1) / 2;
  const rx = w / 2 - radius, ry = h / 2 - radius;
  const data = ctx.getImageData(0, 0, w, h);
  const px = data.data;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const qx = Math.abs(x - cx) - rx;
      const qy = Math.abs(y - cy) - ry;
      const ax = Math.max(qx, 0), ay = Math.max(qy, 0);
      const dist = Math.sqrt(ax * ax + ay * ay) + Math.min(Math.max(qx, qy), 0) - radius;
      // dist < 0 在圆角矩形内、> 0 在外；内部完全不透明，边界外完全透明
      const t = Math.min(Math.max(-dist / fade, 0), 1);
      const eased = t * t * (3 - 2 * t);
      const i = (y * w + x) * 4;
      px[i + 3] = Math.round(px[i + 3] * eased);
    }
  }
  ctx.putImageData(data, 0, 0);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.needsUpdate = true;
  return t;
}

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
 * @param {number} [opts.distance] 屏幕距离（米）
 * @param {boolean} [opts.passthrough] 透视模式（immersive-ar）
 * @param {Function} [opts.onEnd] 会话结束回调
 * @returns {Promise<{close: () => Promise<void>}>}
 */
export async function enterImageXR({ left, right, distance = 2.0, passthrough = false, onEnd }) {
  if (active) await active.close();
  if (!("xr" in navigator)) throw new Error("此浏览器不支持 WebXR");

  const arSupported = await navigator.xr.isSessionSupported("immersive-ar");
  const vrSupported = await navigator.xr.isSessionSupported("immersive-vr");
  if (!arSupported && !vrSupported) {
    throw new Error("设备不支持 immersive-ar / immersive-vr 会话");
  }
  const mode = arSupported ? "immersive-ar" : "immersive-vr";
  if (passthrough && !arSupported) passthrough = false;
  preferredPassthrough = !!passthrough;

  const [texL, texR] = await Promise.all([loadTexture(left), loadTexture(right)]);
  const aspect = texL.image.width / texL.image.height;
  const screenH = SCREEN_W_M / aspect;

  // 透视（immersive-ar）要求 canvas 透明且可见（display:none 会让 Quest 浏览器
  // 不合成 passthrough 层）。XR 期间头显显示的是 XR 层而非页面，透明 canvas 无副作用。
  const canvas = document.createElement("canvas");
  canvas.style.cssText = "position:fixed;inset:0;background:transparent;pointer-events:none;";
  document.body.appendChild(canvas);

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  // 透视模式必须清透明，否则挡住 passthrough 环境。
  renderer.setClearColor(0x000000, passthrough ? 0 : 1);
  renderer.xr.enabled = true;
  renderer.xr.setReferenceSpaceType("local");
  // 禁止边缘分辨率降低（foveated rendering）：three 默认 foveation=1.0（最大）。
  renderer.xr.setFoveation(0);
  // 提高 eye buffer 分辨率：默认渲染 scale 1.0 = Quest 3 每眼 1680x1760；
  // 物理分辨率 2064x2208 对应约 1.23-1.25。这里用 1.55 使 eye buffer 达到
  // 物理分辨率的 1.25 倍：1680x1760 x 1.55 ≈ 2604x2728（即 2064x2208 x 1.25）。
  renderer.xr.setFramebufferScaleFactor(1.55);

  // AR 模式下尝试启用 anchors：屏幕由锚定点钉在现实世界，跟着锚定点
  // 而不是原点重锚定的漂移。设备不支持时 session 照常建立，退回静态 placement。
  const session = await navigator.xr.requestSession(mode, { optionalFeatures: ["anchors"] });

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

  // 透视模式下把屏幕边缘做软淡出（透明渐变），让图片内容融入环境而非矩形卡片。
  const softTex = { L: null, R: null };
  let currentFade = false;
  const screenMat = new THREE.MeshBasicMaterial({ map: texL, transparent: false });

  const applyFade = () => {
    screenMat.transparent = currentFade;
    if (currentFade) {
      if (!softTex.L) softTex.L = makeSoftEdgedTexture(texL.image);
      if (!softTex.R) softTex.R = makeSoftEdgedTexture(texR.image);
    }
    screenMat.needsUpdate = true;
  };

  currentFade = !!passthrough;
  applyFade();
  applyBackdrop(currentFade);
  const _headRight = new THREE.Vector3();
  const _off = new THREE.Vector3();
  screenMat.onBeforeRender = (xrRenderer, _scene, viewCamera) => {
    if (!xrRenderer.xr.isPresenting) return;
    const head = xrRenderer.xr.getCamera();
    _headRight.set(1, 0, 0).applyQuaternion(head.quaternion);
    _off.copy(viewCamera.position).sub(head.position);
    screenMat.map = currentFade
      ? (_off.dot(_headRight) >= 0 ? softTex.R : softTex.L)
      : (_off.dot(_headRight) >= 0 ? texR : texL);
  };
  const screen = new THREE.Mesh(new THREE.PlaneGeometry(SCREEN_W_M, screenH), screenMat);
  screen.position.set(0, 0, 0);
  screenGroup.add(screen);

  // 四角缩放把手：扳机键（buttons[0] = trigger）按住 + 指向角点 → 以对角为轴缩放整张图片。
  // 把手为白色圆角直角 L 形线（texture 的 elbow 在右上、两臂朝左/朝下）；
  // mesh.scale 用 ±1 镜像对齐各角点，mesh 中心 = 角点 - dir * 半边（使 elbow 精确贴住角点）。
  const handleTex = makeCornerHandleTexture();
  const cornerHandles = CORNERS.map((c) => {
    const mesh = new THREE.Mesh(
      new THREE.PlaneGeometry(HANDLE_SIZE, HANDLE_SIZE),
      new THREE.MeshBasicMaterial({ map: handleTex, transparent: true, side: THREE.DoubleSide })
    );
    mesh.position.set(c.dirX * (SCREEN_W_M / 2 - HANDLE_SIZE / 2), c.dirY * (screenH / 2 - HANDLE_SIZE / 2), 0.02);
    mesh.scale.set(c.dirX, c.dirY, 1);
    mesh.visible = false;
    screenGroup.add(mesh);
    return { mesh, dirX: c.dirX, dirY: c.dirY };
  });

  // 屏幕下方两个按钮：切换透视（左，绿）+ 退出 VR（右，红）。
  // 按钮保持原始大小/位置（不随图片缩放）。
  const btnY = -screenH / 2 - BTN.gap - BTN.h / 2;
  // 图片底边不得压住按钮：scale < 1 + 2*(gap - 安全边距)/screenH
  const maxScale = 1 + 2 * (BTN.gap - 0.02) / screenH;
  const exitX = BTN.w / 2 + BTN.pairGap / 2;
  const toggleX = -exitX;
  const exitMat = new THREE.MeshBasicMaterial({ map: makeButtonTexture("退出 VR", "rgba(160,30,30,0.92)") });
  const exit = new THREE.Mesh(new THREE.PlaneGeometry(BTN.w, BTN.h), exitMat);
  exit.position.set(exitX, btnY, 0);
  screenGroup.add(exit);

  const toggleMat = new THREE.MeshBasicMaterial({
    map: makeButtonTexture(
      !arSupported ? "透视不可用" : (passthrough ? "退出透视" : "进入透视"),
      !arSupported ? "rgba(90,90,90,0.92)" : "rgba(30,120,60,0.92)"),
  });
  const toggle = new THREE.Mesh(new THREE.PlaneGeometry(BTN.w, BTN.h), toggleMat);
  toggle.position.set(toggleX, btnY, 0);
  screenGroup.add(toggle);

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
    distance, arSupported,
    passthrough, softTex,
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
    console.warn("[ImageXR] 请求了透视但 environmentBlendMode=" + blend +
      "，see-through 无法生效。请检查头显系统设置里的透视/passthrough 开关。");
  }

  function togglePassthrough() {
    if (!state.arSupported) {
      console.warn("[ImageXR] 设备不支持 immersive-ar，无法切换透视。");
      return;
    }
    state.passthrough = !state.passthrough;
    preferredPassthrough = state.passthrough;
    currentFade = state.passthrough;
    applyFade();
    applyBackdrop(state.passthrough);
    renderer.setClearColor(0x000000, state.passthrough ? 0 : 1);
    const oldMap = toggleMat.map;
    toggleMat.map = makeButtonTexture(
      state.passthrough ? "退出透视" : "进入透视",
      "rgba(30,120,60,0.92)");
    toggleMat.needsUpdate = true;
    if (oldMap) oldMap.dispose();
    if (state.passthrough) {
      const blend2 = session.environmentBlendMode;
      console.log(`[ImageXR] 透视开启 environmentBlendMode=${blend2}`);
      if (blend2 !== "alpha-blend" && blend2 !== "additive") {
        console.warn("[ImageXR] environmentBlendMode=" + blend2 +
          "，see-through 无法生效。请检查头显系统设置里的透视/passthrough 开关。");
      }
    }
  }

  const refSpace = () => renderer.xr.getReferenceSpace();

  let lastTime = null;
  let moveOffset = 0;   // + 表示朝头部方向前进（距离变近）
  let smoothStick = 0;
  let dragX = 0, dragY = 0;   // 屏幕在空间中的 x/y 偏移（抓握拖动产生）
  let panDragging = false;    // 抓握平移拖动进行中
  let dragAnchor = null;      // 抓点相对屏幕中心的 (x, y)
  let screenScale = 1.0;      // 四角拖拽缩放倍率（1.0 = 默认）
  let resizeCorner = null;    // 扳机缩放命中的角点（空 = 未缩放）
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
  const _anchorTmp = { x: 0, y: 0, z: 0 };
  const maybeCreateAnchor = (frame, dist) => {
    if (worldAnchor || worldAnchorFailed || !frame) return;
    if (typeof frame.createAnchor !== 'function') { worldAnchorFailed = true; return; }
    try {
      frame.createAnchor(
        new XRRigidTransform({ x: 0, y: 0, z: -dist }, { x: 0, y: 0, z: 0, w: 1 }),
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
    const minOffset = distance - MOVE_MAX_M;
    const maxOffset = distance - MOVE_MIN_M;
    moveOffset = THREE.MathUtils.clamp(moveOffset + smoothStick * MOVE_SPEED * dt, minOffset, maxOffset);

    // 创建/查询世界锚点（AR 模式 + 设备支持锚点时）：屏幕按锚点位置放置
    maybeCreateAnchor(frame, distance);
    const anchor = anchorPos(frame);
    const gx = anchor ? anchor.x : 0;
    const gy = anchor ? anchor.y : 0;
    const baseZ = anchor ? anchor.z : -distance;
    const planeZ = baseZ + moveOffset;

    // 按当前缩放倍率同步屏幕与四角把手（按钮保持原始大小/位置，不随缩放变化）
    const curW = SCREEN_W_M * screenScale;
    const curH = screenH * screenScale;
    const curHandle = HANDLE_SIZE * screenScale;
    screen.scale.set(screenScale, screenScale, 1);
    for (const h of cornerHandles) {
      h.mesh.position.set(
        h.dirX * (curW / 2 - curHandle / 2),
        h.dirY * (curH / 2 - curHandle / 2),
        0.02);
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

      // 扳机键（buttons[0] = trigger）：命中四角时按**屏幕中心**轴缩放图片
      // （图片中心固定，无论从哪个角触发，四周向外或向内变化）
      if (triggerOn && hitPoint) {
        const localX = hitPoint.x - (dragX + gx);
        const localY = hitPoint.y - (dragY + gy);
        if (!resizeCorner) {
          let bestCorner = null;
          let bestDist = Infinity;
          for (let j = 0; j < CORNERS.length; j++) {
            const c = CORNERS[j];
            const d = Math.hypot(localX - c.dirX * curW / 2, localY - c.dirY * curH / 2);
            if (d < CORNER_HIT_DIST && d < bestDist) { bestDist = d; bestCorner = j; }
          }
          if (bestCorner !== null) {
            const centerX = dragX + gx, centerY = dragY + gy;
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

      // 抓握键（buttons[1] = squeeze）：平移拖动整张屏幕（不参与四角缩放）
      if (squeezeOn && hitPoint && !resizeCorner) {
        if (!panDragging) {
          panDragging = true;
          dragAnchor = { x: hitPoint.x - (dragX + gx), y: hitPoint.y - (dragY + gy) };
        } else {
          dragX = THREE.MathUtils.clamp(hitPoint.x - dragAnchor.x - gx, -DRAG_LIMIT_X, DRAG_LIMIT_X);
          dragY = THREE.MathUtils.clamp(hitPoint.y - dragAnchor.y - gy, -DRAG_LIMIT_Y, DRAG_LIMIT_Y);
        }
      }

      // 角点悬停高亮（光标变红 + 对应把手变红变大）
      if (hitPoint) {
        const localX2 = hitPoint.x - (dragX + gx);
        const localY2 = hitPoint.y - (dragY + gy);
        for (let i = 0; i < CORNERS.length; i++) {
          const c = CORNERS[i];
          const d = Math.hypot(localX2 - c.dirX * curW / 2, localY2 - c.dirY * curH / 2);
          if (d < CORNER_HIT_DIST) { hoverCornerIdx = i; break; }
        }
      }

      // 射线延伸到屏幕平面，打中按钮变红
      const hitToggle = !!hitPoint && Math.abs(hitPoint.x - (dragX + gx + toggleX)) < BTN.w / 2 * 1.25 &&
                        Math.abs(hitPoint.y - (dragY + gy + btnY)) < BTN.h / 2 * 1.6;
      const hitExit = !!hitPoint && Math.abs(hitPoint.x - (dragX + gx + exitX)) < BTN.w / 2 * 1.25 &&
                      Math.abs(hitPoint.y - (dragY + gy + btnY)) < BTN.h / 2 * 1.6;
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
        if (Math.abs(selHit.x - (dragX + gx + toggleX)) < BTN.w / 2 * 1.25 &&
            Math.abs(selHit.y - (dragY + gy + btnY)) < BTN.h / 2 * 1.6) {
          togglePassthrough();
          return;
        }
        if (Math.abs(selHit.x - (dragX + gx + exitX)) < BTN.w / 2 * 1.25 &&
            Math.abs(selHit.y - (dragY + gy + btnY)) < BTN.h / 2 * 1.6) {
          session.end().catch(() => {});
          return;
        }
      }
    }

    if (!squeezeActive) {
      panDragging = false;
      dragAnchor = null;
    }
    if (!triggerActive) resizeCorner = null;

    // 角把手默认隐藏，仅当指针悬停在角点上时显示并高亮
    for (let i = 0; i < cornerHandles.length; i++) {
      const h = cornerHandles[i];
      const active = i === hoverCornerIdx;
      h.mesh.visible = active;
      h.mesh.material.color.setHex(0xffffff);   // 抓点始终白色
      const s = screenScale * (active ? 1.6 : 1.0);   // 抓点等比缩放
      h.mesh.scale.set(h.dirX * s, h.dirY * s, 1);
    }

    // 屏幕保持空间锁定：无锚点时固定在 local 参考空间；有锚点时跟随锚点
    screenGroup.position.set(dragX + gx, dragY + gy, baseZ + moveOffset);
    screenGroup.quaternion.identity();

    // 背景壳跟随头部：无论用户怎么走动，视野始终被 360° 黑底包住
    if (renderer.xr.isPresenting) {
      backdrop.position.copy(renderer.xr.getCamera().position);
    }

    renderer.render(scene, camera);
  });

  return { close: () => session.end().catch(() => {}) };
}

export function isImageXRActive() {
  return active !== null && active.running;
}

function makeCornerHandleTexture() {
  // 白色圆角直角 L 形线：elbow 在画布右上角附近，两臂朝左和朝下（面向屏幕内侧）。
  // lineJoin=round + lineCap=round 让拐角和线头都是圆角。
  const size = 128;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d");
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 16;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  const margin = 12;
  const arm = 88;
  ctx.beginPath();
  ctx.moveTo(size - margin - arm, margin);
  ctx.lineTo(size - margin, margin);
  ctx.lineTo(size - margin, margin + arm);
  ctx.stroke();
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function makeButtonTexture(label, fillStyle) {
  const c = document.createElement("canvas");
  c.width = 512;
  c.height = 176;
  const ctx = c.getContext("2d");
  ctx.fillStyle = fillStyle;
  roundRect(ctx, 4, 4, c.width - 8, c.height - 8, 28);
  ctx.fill();
  ctx.fillStyle = "#fff";
  ctx.font = "bold 72px sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(label, c.width / 2, c.height / 2);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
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
  if (state.softTex.L) state.softTex.L.dispose();
  if (state.softTex.R) state.softTex.R.dispose();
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
    img.onerror = () => rej(new Error("图像加载失败（先运行一次 ImageXR 节点）: " + src));
    img.src = src;
  });
}
