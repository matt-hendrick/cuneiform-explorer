// Check the photo against the recorded dimensions and, when possible, its checksum. The rule is the
// release's photo rule, written for this site:
// the received size, brought down to max_side on its long side as the pipeline keeps the source's photos, must be
// the read size to within a pixel; where the source lets the browser read the bytes and a SHA-256 was recorded, the
// bytes' SHA-256 must match too. Marks then scale by received / read on each axis.

export interface PhotoRecord {
  /** A reference photo can be checked against the release but not tied to the reading. */
  positionsWithheld?: string | null;
  /** Size recorded in the release, [width, height]. */
  read: readonly [number, number];
  /** The long side the pipeline keeps the source's photos at; null: as served. */
  maxSide: number | null;
  /** SHA-256 of the photo as served; null when none was recorded. */
  sha256: string | null;
  /** Whether the source lets the browser read the photo's bytes. */
  cors: boolean;
}

export type PhotoCheck =
  | { ok: true; how: "sha256" | "size"; scale: readonly [number, number]; received: readonly [number, number] }
  | { ok: false; why: "not-loaded" | "sha256" | "size"; received: readonly [number, number] };

/** The size the pipeline keeps a photo of SIZE at: its long side brought down to MAX_SIDE. */
export function keptSize(size: readonly [number, number], maxSide: number | null): [number, number] {
  const [w, h] = size;
  const long = Math.max(w, h);
  if (!maxSide || long <= maxSide) return [w, h];
  const s = maxSide / long;
  return [Math.round(w * s), Math.round(h * s)];
}

/** NATURAL: the received image's natural size; SHA256: of the received bytes, null when the browser could not read them. */
export function photoCheck(rec: PhotoRecord, natural: readonly [number, number], sha256: string | null): PhotoCheck {
  const [w, h] = natural;
  if (!(w > 0 && h > 0)) return { ok: false, why: "not-loaded", received: natural };
  if (sha256 && rec.sha256 && sha256.toLowerCase() !== rec.sha256.toLowerCase()) {
    return { ok: false, why: "sha256", received: natural };
  }
  const [kw, kh] = keptSize(natural, rec.maxSide);
  const [W, H] = rec.read;
  if (Math.abs(kw - W) > 1 || Math.abs(kh - H) > 1) return { ok: false, why: "size", received: natural };
  return { ok: true, how: sha256 && rec.sha256 ? "sha256" : "size", scale: [w / W, h / H], received: natural };
}

/** Whether the browser should fetch the bytes to check their SHA-256 (else it loads the image and checks the size). */
export const checksBytes = (rec: PhotoRecord): boolean => rec.cors && rec.sha256 !== null;

/** A catalogue page can list several images. Identify a separate CDLI detail without linking the file. */
export function photoDetail(url: string, positionsWithheld?: string | null): string | null {
  const file = /^https:\/\/cdli\.earth\/dl\/photo\/(P\d{6}_d\.jpg)(?:[?#]|$)/.exec(url)?.[1];
  if (!file) return null;
  return (positionsWithheld ? "Reference detail file " : "Detail file ") + file;
}

/** The link to a photo at its source: its page where the release has one, else the photo file itself. */
export function photoLink(page: string | null, url: string): { href: string; text: "Photo page" | "Photo file" } {
  return page ? { href: page, text: "Photo page" } : { href: url, text: "Photo file" };
}

const sizeWarning = "A size check alone cannot confirm photo identity.";

/** What the browser could verify about the loaded photo. */
export function checkMessage(c: PhotoCheck, rec: PhotoRecord): string {
  const [W, H] = rec.read;
  const [w, h] = c.received;
  if (rec.positionsWithheld) {
    if (!c.ok && c.why === "not-loaded") return "The photo did not load.";
    if (!c.ok) return "The image does not match the release record.";
    if (c.how === "sha256") return "Photo matches the release checksum.";
    return `Photo size matches the release record (${W}×${H} px). ${sizeWarning}`;
  }
  if (c.ok) {
    return c.how === "sha256"
      ? "The photo the model read: SHA-256 checked."
      : `Photo size checked (${w}×${h} px). ${sizeWarning}`;
  }
  if (c.why === "not-loaded") return "The photo did not load.";
  return c.why === "sha256"
    ? "Photo changed at the source: its SHA-256 differs from the photo the model read. No positions are drawn."
    : `Photo changed at the source: it is now ${w}×${h} px; the model read ${W}×${H} px. No positions are drawn.`;
}

export interface PhotoEvidence {
  url: string | null;
  source: string | null;
  sha256: string | null;
  credit: string | null;
  display?: string | null | undefined;
  display_basis?: string | null | undefined;
  licence?: string | null | undefined;
  licence_url?: string | null | undefined;
}

export function canDisplay(photo: PhotoEvidence, allowed: ReadonlySet<string>): boolean {
  if (photo.licence) return allowed.has(photo.licence);
  return photo.display_basis === "Noncommercial viewing from CDLI. The image stays at its source."
    && !!photo.url?.startsWith("https://cdli.earth/dl/photo/");
}
