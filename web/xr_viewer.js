/**
 * ImageXR — 在当前页面（ComfyUI 主 UI）内拉起 WebXR 会话，
 * 把最新左右眼图像贴到虚拟屏幕上。immersive 会话期间 XR 合成器接管整屏，
 * 会话结束后自动回到 ComfyUI 界面，无需独立 viewer 页面。
 *
 * 渲染走 Three.js（vendor/three.module.js，本地文件无运行时联网）：
 * 会话建立、XRWebGLLayer、每视角投影矩阵、foveation 都由 three 的 WebXRManager 处理。
 *
 * - 会话始终以 immersive-ar 建立（设备支持时，黑底由 clear alpha=1 实现）：
 *   「切换透视」只翻转 clear alpha 并更新按钮文案，无需退出/重进会话；
 *   设备不支持 immersive-ar 时退化为 immersive-vr，透视开关置灰提示。
 * - 参考空间用 local（会话起始头位为原点），屏幕即位于头前 distance 米、眼高位置。
 * - 左眼图给左眼、右眼图给右眼：three 在 XR 下对每个 view 各渲染一次场景，
 *   material.onBeforeRender 收到的 camera 就是当前 view 相机，据此换纹理。
 * - 每个手柄一条激光射线延伸到按钮墙面，端点带圆点光标；射线打中任一按钮
 *   时光标与射线变红。注视点按（gaze）模式只显示中心圆点。
 * - 屏幕下方两个按钮：绿「切换透视」、红「退出 VR」。手柄扳机或注视点按
 *   （select）射线打中即触发；头显 Meta 菜单键同样可以直接结束会话。
 * - 不加载控制器 3D 模型（XRControllerModelFactory 需运行时从 CDN 拉资产，
 *   违反无联网原则），线框射线已足够瞄准。
 */
import * as THREE from "./vendor/three.module.js";

let active = null;
let preferredPassthrough = false;   // 记住用户上次的透视偏好，节点按钮重进时沿用

const SCREEN_W_M = 2.4;          // 虚拟屏幕宽度，高度按图片宽高比
const BTN = { w: 0.36, h: 0.12, gap: 0.18, pairGap: 0.06 };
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
 * @param {number} [opts.distance] 屏幕距离（米）
 * @param {boolean} [opts.passthrough] 透视模式（immersive-ar）
 * @param {Function} [opts.onEnd] 会话结束回调
 * @returns {Promise<{close: () => Promise<void>}>}
 */
export async function enterImageXR({ left, right, distance = 3.0, passthrough = false, onEnd }) {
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

  const session = await navigator.xr.requestSession(mode);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(70, 1, 0.05, 100);
  scene.add(camera);

  const screenMat = new THREE.MeshBasicMaterial({ map: texL });
  const _headRight = new THREE.Vector3();
  const _off = new THREE.Vector3();
  screenMat.onBeforeRender = (xrRenderer, _scene, viewCamera) => {
    if (!xrRenderer.xr.isPresenting) return;
    const head = xrRenderer.xr.getCamera();
    _headRight.set(1, 0, 0).applyQuaternion(head.quaternion);
    _off.copy(viewCamera.position).sub(head.position);
    screenMat.map = _off.dot(_headRight) >= 0 ? texR : texL;
  };
  const screen = new THREE.Mesh(new THREE.PlaneGeometry(SCREEN_W_M, screenH), screenMat);
  screen.position.set(0, 0, -distance);
  scene.add(screen);

  // 屏幕下方两个按钮：切换透视（左，绿）+ 退出 VR（右，红）。
  const btnY = -screenH / 2 - BTN.gap - BTN.h / 2;
  const exitX = BTN.w / 2 + BTN.pairGap / 2;
  const toggleX = -exitX;
  const exitMat = new THREE.MeshBasicMaterial({ map: makeButtonTexture("退出 VR", "rgba(160,30,30,0.92)") });
  const exit = new THREE.Mesh(new THREE.PlaneGeometry(BTN.w, BTN.h), exitMat);
  exit.position.set(exitX, btnY, -distance);
  scene.add(exit);
  const exitRect = { x: exitX, y: btnY, z: -distance, hw: BTN.w / 2, hh: BTN.h / 2 };

  const toggleMat = new THREE.MeshBasicMaterial({
    map: makeButtonTexture(
      !arSupported ? "透视不可用" : (passthrough ? "退出透视" : "进入透视"),
      !arSupported ? "rgba(90,90,90,0.92)" : "rgba(30,120,60,0.92)"),
  });
  const toggle = new THREE.Mesh(new THREE.PlaneGeometry(BTN.w, BTN.h), toggleMat);
  toggle.position.set(toggleX, btnY, -distance);
  scene.add(toggle);
  const toggleRect = { x: toggleX, y: btnY, z: -distance, hw: BTN.w / 2, hh: BTN.h / 2 };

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
    passthrough,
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

  const _origin = new THREE.Vector3();
  const _quat = new THREE.Quaternion();
  const _dir = new THREE.Vector3();
  const refSpace = () => renderer.xr.getReferenceSpace();

  renderer.setAnimationLoop((time, frame) => {
    if (!state.running) return;
    renderer.render(scene, camera);

    // 射线延伸到按钮墙面，打中任一按钮变红。
    for (const { controller, ray, cursor } of controllers) {
      if (!controller.userData.inputSource) {
        ray.visible = false;
        cursor.visible = false;
        continue;
      }
      const pose = frame ? frame.getPose(controller.userData.inputSource.targetRaySpace, refSpace()) : null;
      if (!pose) {
        ray.visible = false;
        cursor.visible = false;
        continue;
      }
      _origin.set(pose.transform.position.x, pose.transform.position.y, pose.transform.position.z);
      _quat.set(
        pose.transform.orientation.x, pose.transform.orientation.y,
        pose.transform.orientation.z, pose.transform.orientation.w,
      );
      _dir.set(0, 0, -1).applyQuaternion(_quat);
      const len = rayLengthToPlane(_origin, _dir, exitRect.z);
      if (len === null) {
        ray.visible = false;
        cursor.visible = false;
        continue;
      }
      ray.visible = !controller.userData.gaze;
      ray.scale.z = len;
      cursor.visible = true;
      cursor.position.z = -len;
      const hit = rayHitsRect(_origin, _dir, exitRect) || rayHitsRect(_origin, _dir, toggleRect);
      const color = hit ? COLOR_HIT : COLOR_IDLE;
      ray.material.color.setHex(color);
      cursor.material.color.setHex(color);
      cursor.scale.setScalar(hit ? 1.8 : 1.0);
    }

    // select（手柄扳机 / 注视点按）→ 射线打按钮 → 切换透视或退出。
    if (pendingSelect) {
      const src = pendingSelect;
      pendingSelect = null;
      const pose = frame ? frame.getPose(src.targetRaySpace, refSpace()) : null;
      if (pose) {
        _origin.set(pose.transform.position.x, pose.transform.position.y, pose.transform.position.z);
        _quat.set(
          pose.transform.orientation.x, pose.transform.orientation.y,
          pose.transform.orientation.z, pose.transform.orientation.w,
        );
        _dir.set(0, 0, -1).applyQuaternion(_quat);
        if (rayHitsRect(_origin, _dir, toggleRect)) {
          togglePassthrough();
          return;
        }
        if (rayHitsRect(_origin, _dir, exitRect)) {
          session.end().catch(() => {});
          return;
        }
      }
    }
  });

  return { close: () => session.end().catch(() => {}) };
}

export function isImageXRActive() {
  return active !== null && active.running;
}

// 射线与 z=planeZ 墙面的交点距离；射线不朝墙面返回 null。
function rayLengthToPlane(origin, dir, planeZ) {
  if (dir.z >= -1e-6) return null;
  const t = (planeZ - origin.z) / dir.z;
  return t > 0 ? t : null;
}

function rayHitsRect(origin, dir, rect) {
  const len = rayLengthToPlane(origin, dir, rect.z);
  if (len === null) return false;
  const px = origin.x + dir.x * len;
  const py = origin.y + dir.y * len;
  const mX = rect.hw * 1.25, mY = rect.hh * 1.6; // 放大命中区，方便瞄准
  return Math.abs(px - rect.x) < mX && Math.abs(py - rect.y) < mY;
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
    img.onerror = () => rej(new Error("图像加载失败（先运行一次 ImageXR 节点）: " + src));
    img.src = src;
  });
}
