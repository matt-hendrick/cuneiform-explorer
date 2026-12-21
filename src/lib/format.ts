// Number formats used across the pages.

/** 0.2901 -> "29.0%". */
export const pct = (x: number, digits = 1): string => `${(x * 100).toFixed(digits)}%`;

/** [0.2603, 0.3235] -> "26.0–32.4%". */
export const ciPct = (ci: readonly number[], digits = 1): string => {
  if (ci.length !== 2) throw new Error(`a confidence interval has two ends, not ${ci.length}`);
  return `${(ci[0]! * 100).toFixed(digits)}–${(ci[1]! * 100).toFixed(digits)}%`;
};

/** 0.7796 -> ".780". */
export const prop = (x: number, digits = 3): string => x.toFixed(digits).replace(/^0(?=\.)/, "");

export const count = (n: number): string => n.toLocaleString("en-US");

/** N and its noun, singular for one: "1 line", "2 lines". */
export const counted = (n: number, one: string, many = `${one}s`): string => `${count(n)} ${n === 1 ? one : many}`;

/** 7544997 -> "7.5 MB". */
export function bytes(n: number): string {
  if (n < 1000) return `${n} B`;
  if (n < 1e6) return `${Math.round(n / 1000)} kB`;
  return `${(n / 1e6).toFixed(1)} MB`;
}

/** "2026-11-26T20:49:12" -> "26 November 2026". */
export function day(iso: string): string {
  const d = new Date(iso.slice(0, 10) + "T12:00:00Z");
  if (Number.isNaN(d.getTime())) throw new Error(`"${iso}" is not a date`);
  return d.toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
}

/** The ISO calendar day of a timestamp, as written (no time-zone shift). */
export const isoDay = (iso: string): string => iso.slice(0, 10);

/** A catalogue value to show, or null when it is missing or a placeholder ("BM —", "-", "?"): the row is left out. */
export function shown(value: string | null): string | null {
  const v = value?.trim() ?? "";
  if (v === "" || /(^|\s)[-—–?]+$/.test(v)) return null;
  return v;
}

/** Preserve partial regnal dates, including a ruler with an unknown year. */
export function referencedDate(value: string | null): string | null {
  const date = value?.trim();
  return !date || /^(?:needed|[0.\s?-]+)$/i.test(date) ? null : date;
}
