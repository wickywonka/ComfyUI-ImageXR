/**
 * ImageXR — 给 ImageXR_VR_Viewer 节点加立体图预览 + 「进入/退出 VR」按钮。
 * 头显浏览器直接打开 ComfyUI 页面（http://localhost:8188，adb reverse），
 * 点按钮在当前页内拉起 immersive-vr / immersive-ar 会话，XR 合成器接管整屏；
 * 退出后回到 ComfyUI 界面。透视（AR）开关在 VR 场景内切换（无退出/重进），不在节点上。
 * 节点每跑一次就覆盖 output/imagexr/latest/{left,right,stereo}.png。
 */
import { app } from "../../../scripts/app.js";
import { enterImageXR, isImageXRActive, closeActiveXR, getPreferredPassthrough } from "./xr_viewer.js";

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
        "width:100%;max-height:340px;object-fit:contain;background:#000;border-radius:4px;min-height:60px;";

      const info = document.createElement("div");
      info.style.cssText =
        "font-size:11px;color:#9ab;min-height:14px;font-family:monospace;white-space:pre-wrap;";
      info.textContent = "Run the workflow to preview the stereo pair.";

      container.appendChild(img);
      container.appendChild(info);
      node.addDOMWidget("imagexr_preview", "IMAGEXR_PREVIEW", container, {
        getValue: () => "",
        setValue: () => {},
      });

      const distWidget = node.addWidget(
        "number", "vr_distance_m", 2.0, null, { min: 1.0, max: 8.0, step: 0.5 }
      );
      if (distWidget) distWidget.serialize = false;

      const vrButton = node.addWidget("button", "进入/退出 VR", null, async () => {
        if (isImageXRActive()) {
          closeActiveXR();
          return;
        }
        if (!node.__leftUrl || !node.__rightUrl) {
          alert("先运行一次工作流生成左右眼图像。");
          return;
        }
        if (!window.isSecureContext) {
          alert(
            "当前页面不是安全上下文，WebXR 不可用。\n\n" +
            "1. 电脑上执行：adb reverse tcp:8188 tcp:8188\n" +
            "2. 头显浏览器打开 ComfyUI：http://localhost:8188\n" +
            "3. 再点此按钮进入 VR"
          );
          return;
        }
        try {
          await enterImageXR({
            left: node.__leftUrl,
            right: node.__rightUrl,
            distance: +distWidget.value || 2.0,
            passthrough: getPreferredPassthrough(),
          });
        } catch (e) {
          console.error(e);
          alert("进入 VR 失败：" + e.message);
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
        img.src = node.__stereoUrl;
        if (message && message.status && message.status[0]) {
          info.textContent = message.status[0];
        }
      };

      node.setSize([720, 460]);
      return result;
    };
  },
});
