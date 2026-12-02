/**
 * ImageXR — 给 ImageXR_VR_Viewer 节点加立体图预览 + 「Web XR」按钮。
 * 头显浏览器打开 ComfyUI 页面（HTTPS 安全上下文），
 * 点按钮在当前页内拉起 immersive-vr / immersive-ar 会话，XR 合成器接管整屏；
 * 退出后回到 ComfyUI 界面。透视（AR）开关在 VR 场景内切换（无退出/重进），不在节点上。
 * 节点每跑一次就覆盖 output/imagexr/latest/{left,right,stereo}.png。
 *
 * 同时兼容 ComfyUI frontend 的 nodes1.0（LiteGraph 旧渲染）与 nodes2.0（Vue 渲染，
 * Comfy.VueNodes.Enabled）。通过 nodeCreated 钩子处理所有节点实例：
 * 旧 LiteGraph 渲染器与新 Vue 渲染器都会调用该钩子，无需 prototype 补丁，
 * Vue 渲染器的 WidgetDOM 会把我们的 DOM 元素挂进 Vue 组件树。
 *
 * 预览行为：
 * - 节点保持用户设置的大小，不再按图片自动调整节点高度；
 * - 手动拖拽节点宽度/高度时，立体图在可用区域内按宽高等比缩放（object-fit: contain），
 *   无论图片是否大于可用区域，都不会超出或盖住按钮。
 */
import { app } from "../../../scripts/app.js";
import { enterImageXR, isImageXRActive, closeActiveXR, getPreferredPassthrough } from "./xr_viewer.js";
import { loadAppLocale, pick } from "./i18n.js";

// 节点高度 = 预览区高度 + 66px（Web XR 按钮 + 上下留白）
const BUTTON_AREA_H = 66;
const DEFAULT_SIZE = [720, 260];

async function setupVRViewer(node) {
  await loadAppLocale();

  const latestUrl = (file) =>
    `/view?filename=${encodeURIComponent(file)}&type=output` +
    `&subfolder=${encodeURIComponent("imagexr/latest")}&_=${Date.now()}`;

  // 预览容器：并排立体图 + 状态行
  const container = document.createElement("div");
  container.style.cssText = "width:100%;display:flex;flex-direction:column;gap:4px;overflow:hidden;";

  const img = document.createElement("img");
  img.alt = "stereo preview";
  img.style.cssText =
    "width:100%;height:100%;object-fit:contain;background:#000;border-radius:4px;display:none;";

  // 空状态占位：未运行工作流（或加载失败）时展示，避免出现破图黑条
  const placeholder = document.createElement("div");
  placeholder.style.cssText =
    "width:100%;min-height:140px;display:flex;align-items:center;justify-content:center;" +
    "border:1px dashed #5a6270;border-radius:4px;color:#8a93a3;font-size:12px;" +
    "font-family:monospace;text-align:center;padding:12px;box-sizing:border-box;";
  placeholder.textContent = pick("请先运行工作流以预览立体图。", "Run the workflow to preview the stereo pair.");

  const info = document.createElement("div");
  info.style.cssText =
    "font-size:11px;color:#9ab;min-height:14px;font-family:monospace;white-space:pre-wrap;display:none;";

  // 根据当前节点尺寸把立体图约束进可用区域（宽 + 高都生效）。
  // 手动拖拽节点大小时会通过 node.onResize 触发，这里持续校正图片的最大显示区域。
  const syncImageFit = () => {
    requestAnimationFrame(() => {
      const availW = node.size?.[0] || DEFAULT_SIZE[0];
      const availH = Math.max((node.size?.[1] || DEFAULT_SIZE[1]) - BUTTON_AREA_H, 120);
      container.style.height = `${availH}px`;
      img.style.maxWidth = `${availW}px`;
      img.style.maxHeight = `${availH}px`;
    });
  };

  const showPlaceholder = (text) => {
    placeholder.textContent = text;
    placeholder.style.display = "flex";
    img.style.display = "none";
    info.style.display = "none";
    syncImageFit();
  };

  img.onload = () => {
    img.style.display = "block";
    placeholder.style.display = "none";
    info.style.display = "block";
    syncImageFit();
  };
  img.onerror = () => showPlaceholder(pick("请先运行工作流以预览立体图。", "Run the workflow to preview the stereo pair."));

  container.appendChild(img);
  container.appendChild(placeholder);
  container.appendChild(info);

  node.addDOMWidget("imagexr_preview", "IMAGEXR_PREVIEW", container, {
    getValue: () => "",
    setValue: () => {},
    // 保留小的固定高度占位：实际图片高度由手动调整节点决定（不再自动改节点大小），
    // 避免旧 LiteGraph 把用户缩小的手动调整限死在图片高度上。
    getMinHeight: () => 150,
  });

  const vrButton = node.addWidget("button", "Web XR", null, async () => {
    if (isImageXRActive()) {
      closeActiveXR();
      return;
    }
    if (!node.__leftUrl || !node.__rightUrl) {
      alert(pick("先运行一次工作流生成左右眼图像。", "Run the workflow first to generate the left/right images."));
      return;
    }
    if (!window.isSecureContext) {
      alert(
        pick(
          "当前页面不是安全上下文，WebXR 不可用。\n1. 用 HTTPS 协议启动 ComfyUI\n2. 在头显浏览器中打开 ComfyUI 地址\n3. 再点「Web XR」按钮进入 Web XR",
          "The current page is not a secure context, so WebXR is unavailable.\n1. Start ComfyUI over HTTPS\n2. Open the ComfyUI address in the headset browser\n3. Then click the 「Web XR」 button to enter Web XR"
        )
      );
      return;
    }
    try {
      await enterImageXR({
        left: node.__leftUrl,
        right: node.__rightUrl,
        passthrough: getPreferredPassthrough(),
      });
    } catch (e) {
      console.error(e);
      alert(pick("进入 Web XR 失败：", "Failed to enter Web XR: ") + e.message);
    }
  });
  if (vrButton) vrButton.serialize = false;

  // 执行完成后刷新预览 + 记录左右眼 URL（带 cache buster 保证是最新图）
  const onExecuted = node.onExecuted;
  node.onExecuted = function (message) {
    if (onExecuted) onExecuted.apply(this, arguments);
    node.__stereoUrl = latestUrl("stereo.png");
    node.__leftUrl = latestUrl("left.png");
    node.__rightUrl = latestUrl("right.png");
    placeholder.style.display = "none";
    img.src = node.__stereoUrl;
    if (message && message.status && message.status[0]) {
      info.textContent = message.status[0];
    }
  };

  // 手动拖拽节点（放大/缩小）时持续校正图片的可视区域
  const origOnResize = node.onResize;
  node.onResize = (size) => {
    if (origOnResize) origOnResize.call(node, size);
    syncImageFit();
  };

  // 保留初始尺寸，仅做初始图片约束校正
  node.setSize(DEFAULT_SIZE);
  syncImageFit();
}

app.registerExtension({
  name: "imagexr.vr-viewer",
  // nodeCreated 钩子：在 nodes1.0（LiteGraph）与 nodes2.0（Vue）渲染器下
  // 都会被调用，无需基于 prototype 的补丁。
  async nodeCreated(node) {
    if (node.constructor.comfyClass !== "ImageXR_VR_Viewer") return;
    await setupVRViewer(node);
  },
});
