/**
 * ImageXR — locale resolution for the extension's own UI strings.
 *
 * Text must follow the app's active locale (Comfy.Locale setting), not the
 * browser language: the two can differ (e.g. the UI is switched to English
 * while the browser prefers zh). The setting is stored server-side and read
 * via the app's API; it is cached after the first load and reused for every
 * string the extension renders.
 */
import { app } from "../../../scripts/app.js";

let appLocale = null;

export async function loadAppLocale() {
  if (appLocale) return appLocale;
  try {
    appLocale = await app.api.getSetting("Comfy.Locale");
  } catch {
    appLocale = null;
  }
  return appLocale;
}

export function isZh() {
  return (appLocale || "en").toLowerCase().startsWith("zh");
}

export function pick(zh, en) {
  return isZh() ? zh : en;
}
