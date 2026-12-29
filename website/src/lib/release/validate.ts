// JSON Schema checks against the release's own schema.json, and the comparison of that schema with the contract the
// site's types were written for.
import { Ajv2020 } from "ajv/dist/2020.js";

export class ReleaseError extends Error {
  override name = "ReleaseError";
}

export interface Validator {
  check(value: unknown): boolean;
  /** The last failed check's errors, one line. */
  message(): string;
}

export function validator(schema: object): Validator {
  const ajv = new Ajv2020({ allErrors: true, strict: true, strictTypes: false });
  const validate = ajv.compile(schema);
  return {
    check: (value) => validate(value),
    message: () => ajv.errorsText(validate.errors, { dataVar: "" }),
  };
}

/** Documentation keys: a change to them does not change the contract. */
const PROSE = new Set(["title", "description"]);
/** Top-level keys of schema.json that are content, not shape: the withheld reasons' sentences, which the site shows
 * from release.json (checked there as an object of strings, and every tablet's reason against its keys). */
const CONTENT = new Set(["withheld_reasons"]);

function listDifference(a: unknown[], b: unknown[], path: string): string | null {
  if (a.length !== b.length) return `${path || "/"}: ${a.length} items against ${b.length}`;
  for (let i = 0; i < a.length; i++) {
    const d = schemaDifference(a[i], b[i], `${path}/${i}`);
    if (d) return d;
  }
  return null;
}

function objectDifference(a: Record<string, unknown>, b: Record<string, unknown>, path: string): string | null {
  const keys = new Set([...Object.keys(a), ...Object.keys(b)].filter((k) => !PROSE.has(k) && !(path === "" && CONTENT.has(k))));
  for (const k of keys) {
    if (!(k in a)) return `${path}/${k}: new in the release's schema`;
    if (!(k in b)) return `${path}/${k}: missing from the release's schema`;
    const d = schemaDifference(a[k], b[k], `${path}/${k}`);
    if (d) return d;
  }
  return null;
}

const isObject = (x: unknown): x is Record<string, unknown> => x !== null && typeof x === "object" && !Array.isArray(x);

/** Where schema B differs from A, ignoring titles, descriptions and top-level content; null when they are the same
 * contract. */
export function schemaDifference(a: unknown, b: unknown, path = ""): string | null {
  if (Array.isArray(a) && Array.isArray(b)) return listDifference(a, b, path);
  if (isObject(a) && isObject(b)) return objectDifference(a, b, path);
  if (Array.isArray(a) || Array.isArray(b) || isObject(a) || isObject(b)) return `${path || "/"}: of different kinds`;
  return Object.is(a, b) ? null : `${path || "/"}: ${JSON.stringify(a)} against ${JSON.stringify(b)}`;
}
