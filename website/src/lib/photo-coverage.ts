// What a reader is shown about the parts of a photo the reader returned text from: the Photo coverage list of a tablet
// page (src/components/PhotoPanel.astro) and the photos of withheld tablets that can be inspected
// (src/pages/withheld/[reason]/[...page].astro). The guide describes both from here.
import type { TabletRow } from "./release/types";

/** Only the reader's explicit photo review distinguishes a mixed plate from other skipped views. */
export function mixedPanel(atf?: string): string | undefined {
  return atf?.match(/^# (obverse|reverse): not read \(this panel shows a different tablet\)$/m)?.[1];
}

type SurfaceState = NonNullable<TabletRow["surface_coverage"]>["surfaces"][number]["state"];

/** The Photo coverage label of each surface state, in the order the guide lists them. */
export const SURFACE_STATE_TEXT: Record<SurfaceState, string> = {
  text: "Read",
  partial: "Partly read",
  empty: "Checked, no lines returned",
  skipped: "Not read",
  unavailable: "No separate view used",
  catalogue: "Catalogue mention only",
};

/** The release's name for an area flagged during photo preparation: always skipped, with no lines and no face box.
 * It is the one surface name that may repeat in a tablet's coverage. */
export const EDGE_CANDIDATE = "Candidate region in edge selection";

/** How the Photo coverage list shows an entry: its heading, what the reader did, and whether it can have a Zoom. */
export function coverageEntry({ surface, state, lines }: NonNullable<TabletRow["surface_coverage"]>["surfaces"][number]) {
  if (surface === EDGE_CANDIDATE) {
    return { heading: "Another area of the photo", detail: "Not read separately. It may overlap another view.", zoom: false };
  }
  const count = lines > 0 ? ` \u00b7 ${lines} ${lines === 1 ? "line" : "lines"}` : "";
  return { heading: surface.charAt(0).toUpperCase() + surface.slice(1), detail: SURFACE_STATE_TEXT[state] + count, zoom: true };
}

function missingSurfaces(advisories: TabletRow["advisories"]) {
  return new Set(advisories?.filter((a) => a.kind === "missing_text" && a.status === "flagged").map((a) => a.surface));
}

/** Lead with missing main surfaces. An empty reading makes no claim about visible writing. */
export function coverageCue(coverage: TabletRow["surface_coverage"], advisories?: TabletRow["advisories"]): string | null {
  const surfaces = coverage?.surfaces ?? [];
  const flagged = missingSurfaces(advisories);
  const states = new Set(surfaces.filter((s) => s.surface !== EDGE_CANDIDATE).map((s) => s.state));
  const skipped = states.has("skipped"), partial = states.has("partial");
  const cues: string[] = [];
  for (const entry of surfaces) {
    if (!["obverse", "reverse"].includes(entry.surface)) continue;
    const { heading } = coverageEntry(entry);
    if (entry.state === "empty" && !flagged.has(entry.surface)) {
      cues.push(`${heading} returned no lines`);
    }
    if (entry.state === "unavailable") cues.push(`No separate ${entry.surface} view used`);
  }
  if (skipped && partial) cues.push("Some views not read or partly read");
  else if (skipped) cues.push("Some views not read");
  else if (partial) cues.push("Some views partly read");
  if (surfaces.some((s) => s.surface === EDGE_CANDIDATE)) cues.push("Additional area to inspect");
  return cues.join(" \u00b7 ") || null;
}

/** Withholding reasons that leave a photo with no line of text, whose photo the withheld list lets a reader inspect. */
export const INSPECT_REASONS = ["photo_small", "few_signs_detected", "no_lines"] as const;

/** A withheld tablet whose photo the withheld list can show: one of INSPECT_REASONS, with a photo and its read size. */
export function inspectable(t: TabletRow): boolean {
  return (INSPECT_REASONS as readonly (string | null)[]).includes(t.withheld)
    && t.photo_display === "inline" && !!t.photo_url && !!t.photo_read_width && !!t.photo_read_height;
}
