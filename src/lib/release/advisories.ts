export interface SurfaceAdvisory {
  surface: string;
  kind: "repeat" | "missing_text";
  status: "flagged" | "clear" | "unchecked";
  evidence: {
    tokens?: number | null;
    top_share?: number | null;
    boxes?: number | null;
    signs?: number | null;
    min_boxes?: number | null;
    score_threshold?: number | null;
    unchecked?: "no_detector_report" | "surface_not_covered" | null;
  };
}

function validAdvisory({ kind, status, evidence: e }: SurfaceAdvisory): boolean {
  if (status === "unchecked") {
    return e.unchecked != null && Object.entries(e).every(([key, v]) => key === "unchecked" || v == null);
  }
  if (e.unchecked != null) return false;
  return checkedEvidence(kind, status === "flagged", e);
}

function checkedEvidence(kind: SurfaceAdvisory["kind"], flagged: boolean, e: SurfaceAdvisory["evidence"]): boolean {
  if (kind === "repeat") {
    return e.tokens != null && e.boxes == null && e.signs == null
      && flagged === (e.tokens >= 2 && e.top_share === 1);
  }
  return e.boxes != null && e.signs != null && e.min_boxes != null && e.score_threshold != null && e.tokens == null
    && flagged === (e.boxes >= e.min_boxes && e.signs === 0);
}

export function validAdvisories(rows: SurfaceAdvisory[] | null | undefined, withheld: string | null): boolean {
  if (!rows) return true;
  if (withheld !== null && !["photo_small", "few_signs_detected", "no_lines"].includes(withheld)) return false;
  const keys = new Set(rows.map((a) => a.kind + ":" + a.surface));
  return keys.size === rows.length && rows.every(validAdvisory);
}
