import type { Request } from "../lib/search/engine";
import { withheldNotices, type WithheldIndex } from "../lib/search/withheld";
import { shared } from "./search-chunks";
import { getJson } from "./search-source";

const withheld = shared(() => getJson<WithheldIndex>("/data/search/withheld.json"));

export async function lookupWithheld(req: Request, manifest: string) {
  if (req.mode !== "ids" || !req.text.trim()) return [];
  try {
    return withheldNotices(await withheld(), manifest, req.text);
  } catch (e) {
    return `Could not check withheld tablets. ${(e as Error).message}`;
  }
}

export function showWithheld(notices: Awaited<ReturnType<typeof lookupWithheld>>, status: HTMLElement, notes: HTMLElement, count: number) {
  if (typeof notices === "string") {
    const li = document.createElement("li");
    li.textContent = notices;
    notes.append(li);
    return;
  }
  if (!notices.length) return;
  if (!count) status.textContent = notices.some(n => n.editions?.length) ? "No indexed text" : "No matching text";
  status.append(". Photo reading withheld.");
  for (const { id, href, reason, editions } of notices) {
    const li = document.createElement("li");
    const link = document.createElement("a");
    link.href = href;
    link.textContent = `View ${id} in withheld tablets`;
    li.append(link, ". ", reason);
    for (const edition of editions ?? []) {
      const source = document.createElement("a");
      source.href = edition.url;
      source.textContent = edition.label;
      li.append(" · ", source);
    }
    notes.append(li);
  }
}
