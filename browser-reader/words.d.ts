/** Start a dedicated words.js worker after terminating the face worker. No image required. */
export interface WordRequest {
  period: string;
  lines: string[][];
}

export interface WordSuggestion {
  /** Unmarked transliteration, with literal sign spellings where the Reader abstained. */
  text: string;
  /** Zero-based indices into the corresponding input line. Split signs can share an index. */
  indices: number[];
  /** A literal sign was substituted for an incompatible value. Do not offer this as a word. */
  withheld: boolean;
}

export type WordResponse =
  | {event: 'loading' | 'running' | 'checking'}
  | {event: 'bytes'; loaded: number; total: number}
  | {event: 'error'; message: string}
  | {event: 'done'; result: {words: (WordSuggestion[] | null)[]}}; // null = unsupported line
