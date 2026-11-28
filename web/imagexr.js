/**
 * ImageXR — 给 ImageXR_VR_Viewer 节点加立体图预览 + 「Web XR」按钮。
 * 头显浏览器打开 ComfyUI 页面（HTTPS 安全上下文），
 * 点按钮在当前页内拉起 immersive-vr / immersive-ar 会话，XR 合成器接管整屏；
 * 退出后回到 ComfyUI 界面。透视（AR）开关在 VR 场景内切换（无退出/重进），不在节点上。
 * 节点每跑一次就覆盖 output/imagexr/latest/{left,right,stereo}.png。
 */
import { app } from "../../../scripts/app.js";
import { enterImageXR, isImageXRActive, closeActiveXR, getPreferredPassthrough } from "./xr_viewer.js";

// 与 ComfyUI 前端自动检测的语言一致：跟随浏览器语言（zh → 中文，其余 → 英文）
const isZh = () =>
  (navigator.languages && navigator.languages.length ? navigator.languages : [navigator.language])
    .some((l) => (l || "").toLowerCase().startsWith("zh"));
const pick = (zh, en) => (isZh() ? zh : en);

app.registerExtension({
  name: "imagexr.vr-viewer",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "ImageXR_VR_Viewer") return;

    const onCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = onCreated ? onCreated.apply(this, arguments) : undefined;
      const node = this;

      const latestUrl = (file) =>
        `/view?filename=${encodeURIComponent(file)}&type=output` +
        `&subfolder=${encodeURIComponent("imagexr/latest")}&_=${Date.now()}`;

      // 预览容器：并排立体图 + 状态行
      const container = document.createElement("div");
      container.style.cssText = "width:100%;display:flex;flex-direction:column;gap:4px;";

      const img = document.createElement("img");
      img.alt = "stereo preview";
      img.style.cssText =
        "width:100%;height:auto;background:#000;border-radius:4px;display:none;";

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

      const showPlaceholder = (text) => {
        placeholder.textContent = text;
        placeholder.style.display = "flex";
        img.style.display = "none";
        info.style.display = "none";
        fitNode();
      };

      img.onload = () => {
        img.style.display = "block";
        placeholder.style.display = "none";
        info.style.display = "block";
        fitNode();
      };
      img.onerror = () => showPlaceholder(pick("请先运行工作流以预览立体图。", "Run the workflow to preview the stereo pair."));

      container.appendChild(img);
      container.appendChild(placeholder);
      container.appendChild(info);
      // 根据内容（占位框 / 图像高度）调整节点高度，使预览区宽度随节点缩放，高度随图自然变化
      const fitNode = () => {
        requestAnimationFrame(() => {
          const h = container.offsetHeight + 66; // + Web XR 按钮与上下留白
          const w = node.size[0] || 720;
          node.setSize([w, Math.max(h, 180)]);
        });
      };

      node.addDOMWidget("imagexr_preview", "IMAGEXR_PREVIEW", container, {
        getValue: () => "",
        setValue: () => {},
        getMinHeight: () => container.offsetHeight || 150,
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

      node.setSize([720, 260]);
      fitNode();
      return result;
    };
  },
});
