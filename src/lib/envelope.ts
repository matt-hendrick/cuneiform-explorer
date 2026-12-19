import type { EnvelopePhoto } from "./release/types";

export function isEnvelope(surface: string) {
  return surface === "envelope" || surface.startsWith("envelope ");
}

export function envelopeSource(photo?: EnvelopePhoto | null) {
  return photo ? [photo.source, photo.credit, photo.page_url].filter(Boolean).join(", ") : "Envelope photo unavailable";
}
