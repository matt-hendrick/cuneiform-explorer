import type { PhotoRecord } from "../lib/photo-check";
import type { Region } from "./photo-view";
import { element } from "./photo-controls";

export function stripCanvas(img: HTMLImageElement, read: PhotoRecord["read"], region: Region) {
  const canvas = element("canvas", "", "mt-1 block max-h-72 max-w-full bg-shade");
  const scale = Math.min(1400 / region.width, 700 / region.height);
  canvas.width = Math.max(1, Math.round(region.width * scale));
  canvas.height = Math.max(1, Math.round(region.height * scale));
  canvas.setAttribute("aria-hidden", "true");
  const ctx = canvas.getContext("2d")!;
  ctx.drawImage(img, canvas.width / 2 - region.x * scale, canvas.height / 2 - region.y * scale,
    read[0] * scale, read[1] * scale);
  return canvas;
}
