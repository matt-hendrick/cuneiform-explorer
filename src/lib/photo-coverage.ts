// What a reader is shown about the parts of a photo the reader returned text from: the Photo coverage list of a tablet
// page (src/components/PhotoPanel.astro) and the photos of withheld tablets that can be inspected
// (src/pages/withheld/[reason]/[...page].astro). The guide describes both from here.
import type { TabletRow } from "./release/types";

type SurfaceState = NonNullable<TabletRow["surface_coverage"]>["surfaces"][number]["state"];

/** The Photo coverage label of each surface state, in the order the guide lists them. */
export const SURFACE_STATE_TEXT: Record<SurfaceState, string> = {
  text: "Read",
  partial: "Partly read",
  empty: "Checked, no lines found",
  skipped: "Not read",
  unavailable: "View unavailable",
  catalogue: "Catalogue mention only",
};

/** The heading of a photo region the reader assigned to no surface: listed as skipped, with no face box to zoom to. */
export const UNASSIGNED_REGION = "Unassigned photo region";

/** Whether a coverage entry can have a Zoom: only a named surface, which may have a face box. */
export const zoomable = (surface: string): boolean => surface !== UNASSIGNED_REGION;

/** The cue on the folded Photo coverage list where the release records a view not read or only partly read; null
 * otherwise. It says what the reader did, not whether the view has writing. */
export function coverageCue(coverage: TabletRow["surface_coverage"]): string | null {
  const states = new Set(coverage?.surfaces.map((s) => s.state));
  const skipped = states.has("skipped"), partial = states.has("partial");
  if (skipped && partial) return "Some views not read or partly read";
  if (skipped) return "Some views not read";
  return partial ? "Some views partly read" : null;
}

/** Withholding reasons that leave a photo with no line of text, whose photo the withheld list lets a reader inspect. */
export const INSPECT_REASONS = ["photo_small", "few_signs_detected", "no_lines"] as const;

/** A withheld tablet whose photo the withheld list can show: one of INSPECT_REASONS, with a photo and its read size. */
export function inspectable(t: TabletRow): boolean {
  return (INSPECT_REASONS as readonly (string | null)[]).includes(t.withheld)
    && !!t.photo_url && !!t.photo_read_width && !!t.photo_read_height;
}
