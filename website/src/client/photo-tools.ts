// The photo panel's controls above the photo: layer switches and the zoom and line toolbar (styles in
// src/styles/photo-panel.css). Shared markup for the tablet page (PhotoPanel.astro) and the browser Reader;
// photo-layers.ts, photo-view.ts and line-navigation.ts find the controls by their data attributes.

export const PHOTO_LAYERS = {
  dots: "Sign positions",
  paths: "Line traces",
  confidence: "Confidence",
  faces: "Inferred faces",
} as const;

export type PhotoLayer = keyof typeof PHOTO_LAYERS;

/** The controls' HTML: switches for LAYERS (disabled until an overlay is drawn) and the toolbar (hidden until a photo
 * is shown). TO_TEXT adds the "Go to line" button that returns from the photo to the selected line's text. */
export function photoToolsHtml(layers: readonly PhotoLayer[], toText: boolean): string {
  const switches = layers.map((key) => `<label><input type="checkbox" data-layer="${key}" checked> ${PHOTO_LAYERS[key]}</label>`);
  return `<fieldset data-layers disabled><legend>Photo overlays</legend>${switches.join("")}</fieldset>` +
    `<div data-tools hidden>` +
    `<button type="button" data-out aria-label="Zoom out">−</button>` +
    `<button type="button" data-in aria-label="Zoom in">+</button>` +
    `<button type="button" data-fit>Full photo</button>` +
    `<span data-lines hidden>` +
    `<button type="button" data-prev aria-label="Previous linked line">↑</button>` +
    `<button type="button" data-strip>Line strip</button>` +
    `<button type="button" data-next aria-label="Next linked line">↓</button>` +
    `</span>` +
    (toText ? `<button type="button" data-to-text hidden>Go to line</button>` : "") +
    `</div>`;
}
