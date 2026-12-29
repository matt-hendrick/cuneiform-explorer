// The shared photo panel as one module, for the browser Reader's bundle (browser-reader/build-photo.mjs). The tablet
// page imports the same modules directly.
export { photoToolsHtml, PHOTO_LAYERS } from "./photo-tools";
export { photoView, type Region } from "./photo-view";
export { drawOverlay, type OverlayLine } from "./photo-overlay";
export { lineNavigation } from "./line-navigation";
export { lightMarks, markSigns, onHover, onMarkClick, photoMark } from "./photo-marks";
export { applyLayers, initLayers } from "./photo-layers";
export { lineBounds } from "../lib/line-bounds";
export { CONFIDENCE_CLASSES, confidenceClass } from "../lib/confidence";
