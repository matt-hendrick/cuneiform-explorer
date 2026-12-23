import { isEnvelope } from "../lib/envelope";
import type { Names } from "../lib/search/data";

/** A single shortcut must identify the object for every match, including folded lines. */
export function resultSurface(surfaces: (string | undefined)[]) {
  const first = surfaces[0];
  if (first && surfaces.every(s => s && isEnvelope(s) === isEnvelope(first))) return first;
  return undefined;
}

/** The edition URL is never a photo fallback. */
export function previewPhoto(names: Pick<Names, "photo" | "envelope">, surface?: string) {
  if (!surface) return;
  const envelope = isEnvelope(surface);
  const photo = envelope ? names.envelope : names.photo;
  if (!photo) return;
  const [source, href, credit] = photo;
  if (!source || !URL.canParse(href) || !/^https?:\/\//i.test(href)) return;
  if (photo[3]) return { href, label: source + " reference photo", credit };
  const kind = envelope ? "envelope photo" : "photo";
  const label = source + " " + kind + (/\.(?:jpe?g|png|webp)$/i.test(new URL(href).pathname) ? "" : " source");
  return { href, label, credit };
}
