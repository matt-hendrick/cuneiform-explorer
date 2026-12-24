// Parse the structure of a released draft. Keep the original text and its
// terminators intact, including a possible final line without a newline.
export interface EditionSource {
  tablet: string;
  release: string;
  photo: string;
  url: string;
  sha256: string;
}

export interface Reading {
  row: number;
  section: string;
  label: string;
  prefix: string;
  original: string;
}

// ATF object directives; every other non-column directive names a face or surface.
const OBJECT = /^(tablet|envelope|prism|bulla|object\b|fragment\b)/;

export function parseEdition(text: string, id: string, expected: number) {
  const rows = text.split(/(?<=\n)/);
  const header = (rows[0] ?? "").replace(/^\uFEFF/, "").trimEnd();
  // C-ATF uses the designation to identify a text without a CDLI P-number.
  const code = header.split(/\s/, 1)[0];
  const matches = code === "&X000000"
    ? !/^P\d{6}$/.test(id) && header === "&X000000 = " + id
    : code === "&" + id;
  if (!matches) throw new Error("The ATF tablet identifier differs from the release.");
  const readings: Reading[] = [];
  // An object directive (@tablet, @envelope, ...) stays active across the face
  // directives that follow it, so an envelope's reverse is not labelled as the
  // tablet's. The tablet itself is left out of labels once a face is named.
  let object = "";
  let face = "";
  let column = "";
  rows.forEach((raw, row) => {
    const line = raw.replace(/\r?\n$/, "");
    if (!row || !line.trim() || /^[#$]/.test(line)) return;
    if (line.startsWith("@")) {
      const directive = line.slice(1).trim();
      if (directive.startsWith("column ")) column = directive;
      else if (OBJECT.test(directive)) [object, face, column] = [directive, "", ""];
      else [face, column] = [directive, ""];
      return;
    }
    const match = /^((\d+'*)\.[ \t]+)(.+)$/.exec(line);
    if (!match || !(object || face)) throw new Error(`Unsupported ATF structure at row ${row + 1}.`);
    const section = [object === "tablet" && face ? "" : object, face, column].filter(Boolean).join(", ");
    readings.push({ row, section, label: match[2]!, prefix: match[1]!, original: match[3]! });
  });
  if (readings.length !== expected) throw new Error(`Expected ${expected} readings, found ${readings.length}.`);
  return { rows, readings };
}

function balanced(text: string) {
  const stack: string[] = [];
  const close: Record<string, string> = { "(": ")", "[": "]", "{": "}" };
  for (const c of text) {
    if (c === "|" && stack.at(-1) !== "|") stack.push("|");
    else if (close[c]) stack.push(close[c]);
    else if (")]}|".includes(c) && c !== stack.pop()) return false;
  }
  return !stack.length;
}

// A deliberately limited structural check on edited readings only. The
// catalogue of valid sign values and complete ATF grammar are not inferred.
export function readingProblem(text: string): string | null {
  if (!text.trim()) return "Enter a reading or use x for an unreadable sign.";
  if (/[^a-zA-Z0-9 ,'?#[\]{}()@&|+./-]/.test(text)) return "Use one ASCII C-ATF reading without directives or line breaks.";
  if (!balanced(text) || /\[ *\]|\{ *\}|\( *\)|\|\|/.test(text)) return "Check brackets, determinatives, parentheses and compound signs.";
  if (text.trim() !== text || /(^|[ -])[-?#]|-( |$)|[?#]{3}|\?\?|##|\[\s|\s\]|\[[?#]/.test(text)) {
    return "Check spacing, sign separators and uncertainty or damage marks.";
  }
  if (/(^|[^a-zA-Z0-9])@|@(?![a-zA-Z]\b)|(^|[^0-9])\/|\/(?!\d)|[?#][a-zA-Z0-9]/.test(text)) {
    return "Unsupported sign modifier or fraction.";
  }
  const simple = text.replace(/\|[^|]+\|/g, "A");
  if (/[.&+]/.test(simple) || /(^|[ -])[^a-zA-Z0-9 -]+(?= |-|$)/.test(simple)) return "Unsupported punctuation outside a compound.";
  return null;
}

export type Edition = ReturnType<typeof parseEdition>;

export function reviseEdition(edition: Edition, source: EditionSource, edits: Map<number, string>) {
  const rows = edition.rows.slice();
  const changes = [];
  for (const line of edition.readings) {
    const revised = edits.get(line.row);
    if (revised === undefined || revised === line.original) continue;
    const problem = readingProblem(revised);
    if (problem) throw new Error(`${line.section} ${line.label} · ${problem}`);
    const ending = /\r?\n$/.exec(rows[line.row]!)?.[0] ?? "";
    rows[line.row] = line.prefix + revised + ending;
    changes.push({ originalRow: line.row + 1, section: line.section, label: line.label, original: line.original, revised });
  }
  if (changes.length) {
    const eol = rows[0]!.endsWith("\r\n") ? "\r\n" : "\n";
    const comments = [
      `# personal copy: ${changes.length} revised reading(s) from Cuneiform Explorer release ${source.release}`,
      `# original: ${source.url}`,
      `# original SHA-256: ${source.sha256}`,
      `# photo source: ${source.photo}`,
      ...changes.map((c) => `# original row ${c.originalRow} (${c.section} ${c.label}): ${c.original}`),
    ];
    rows.splice(1, 0, ...comments.map((line) => line.replace(/[\r\n]/g, " ") + eol));
  }
  return { atf: rows.join(""), record: { format: "cuneiform-explorer-atf-changes-1", source, changes } };
}
