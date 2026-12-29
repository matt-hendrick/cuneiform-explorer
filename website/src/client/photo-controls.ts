import type { Witness } from "../lib/concordance";
import { bytes } from "../lib/format";
import { checkMessage, photoDetail, photoLink } from "../lib/photo-check";
import { loadPhoto } from "./load-photo";

export function element<K extends keyof HTMLElementTagNameMap>(tag: K, text = "", className = "") {
  return Object.assign(document.createElement(tag), { textContent: text, className });
}
export function link(text: string, href: string) {
  return Object.assign(element("a", text), { href });
}

export function envelopeLink(photo: Witness["envelope"]) {
  const p = element("p", "", "text-sm text-muted");
  if (photo) {
    p.append(link("Envelope photo page", photo.page_url), " · ", photo.source);
    if (photo.credit) p.append(" · ", photo.credit);
    if (photo.licence && photo.licence_url) p.append(" · ", link(photo.licence, photo.licence_url));
    if (photo.display === "inline") p.append(" · ", link("Open envelope photo", photo.url));
  } else p.textContent = "Envelope photo unavailable in this release.";
  return p;
}

function photoCredit(photo: Witness["photo"]) {
  const source = element("p", "", "text-muted");
  const at = photoLink(photo.page, photo.url);
  const inline = photo.display === "inline";
  if (!inline) source.append(link(at.text, at.href), photo.credit === `Photo via ${photo.source}` ? "" : ` at ${photo.source}`, " (source only)");
  else source.append(photo.source);
  const detail = photoDetail(photo.url, photo.positionsWithheld);
  if (detail) source.append(" \u00b7 ", detail);
  source.append(" · ", photo.bytes === null ? "size not recorded" : bytes(photo.bytes));
  if (photo.credit) source.append(" · ", photo.credit);
  if (photo.positionsWithheld) source.append(" · ", photo.positionsWithheld);
  if (inline) source.append(" · ", link(at.text, at.href));
  if (photo.licence && photo.licence_url) source.append(" · ", link(photo.licence, photo.licence_url));
  return source;
}

export function photoControls(photo: Witness["photo"], draws: ((image: HTMLImageElement) => void)[], note: string, mode: "default" | "compare" = "default") {
  const source = photoCredit(photo);
  const control = element("div", "", "mt-2");
  const status = element("p", "", "text-muted");
  status.ariaLive = "polite";
  if (draws.length && photo.display === "inline") {
    if (mode !== "compare" && photo.overlayCredit && !photo.positionsWithheld) {
      source.append(" · ", link("Explorer overlays", "/guide/citing/#photographs"));
    }
    const button = element("button", "Load photo", "border border-muted px-3 py-1");
    button.type = "button";
    button.dataset.loadPhoto = "";
    button.onclick = async () => {
      button.disabled = true;
      status.textContent = "Loading photo…";
      try {
        const { img, check } = await loadPhoto(photo.url, photo);
        status.textContent = mode === "compare" && check.ok ? "" : checkMessage(check, photo);
        if (check.ok) {
          for (const draw of draws) draw(img);
          if (note) status.append(" ", note);
        }
        button.remove();
      } catch {
        button.disabled = false;
        status.textContent = "The photo did not load from its source.";
      }
    };
    control.append(button);
  }
  return [source, control, status];
}
