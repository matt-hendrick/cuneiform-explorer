export interface Finding {
  id: string;
  date: string;
  topic: string;
  title: string;
  hypothesis: string;
  result: string;
  implication: string;
  outcome: "positive" | "negative" | "mixed" | "inconclusive";
  related: string[];
  sources: string[];
}

export interface Study {
  id: string;
  title: string;
  authors: string;
  year: number;
  url: string;
  relevance: string;
  year_kind: "published" | "consulted";
  venue: string;
  type?: string;
  doi?: string;
}

export interface Series {
  id: string;
  title: string;
  scope: string;
  metric: string;
  unit: "%";
  lowerBetter: boolean;
  points: { date: string; label: string; value: number; source: string; linked?: number; exact?: number; eligible?: number; system?: string }[];
}

export interface Notebook {
  version: 1;
  findings: Finding[];
  literature: Study[];
  series: Series[];
}

export function searchTerms(value: string) {
  return value.normalize("NFKD").replace(/\p{M}/gu, "").toLowerCase().trim().split(/\s+/u).filter(Boolean);
}

export function matchesTerms(text: string, terms: string[]) {
  return terms.every(term => term.length > 2 ? text.includes(term) : text.split(/[^\p{L}\p{N}]+/u).includes(term));
}

export function chartData(series: Series) {
  const { points } = series;
  const values = points.map(p => p.value);
  if (values.length < 2 || !values.every(v => Number.isFinite(v) && v >= 0)) {
    throw new Error("Invalid series " + series.id);
  }
  const top = Math.max(10, Math.ceil(Math.max(...values) / 10) * 10);
  return {
    top,
    points: points.map((p, i) => ({ ...p, x: 100 * i / (values.length - 1), y: 100 * (1 - p.value / top) })),
  };
}
