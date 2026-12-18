import type { Witness } from "../lib/concordance";
import { bytes } from "../lib/format";
import { checkMessage, photoLink } from "../lib/photo-check";
import { loadPhoto } from "./load-photo";

export function element<K extends keyof HTMLElementTagNameMap>(tag: K, text = "", className = "") {
  return Object.assign(document.createElement(tag), { textContent: text, className });
}
export function link(text: string, href: string) {
  return Object.assign(element("a", text), { href });
}

export function envelopeLink(photo: Witness["envelope"]) {
  const p = element("p", "", "text-sm text-muted");
  if (photo) p.append(link("Open envelope photo", photo.url), " · ", photo.credit || photo.source);
  else p.textContent = "Envelope photo unavailable in this release.";
  return p;
}

export function photoControls(photo: Witness["photo"], draws: ((image: HTMLImageElement) => void)[], note: string) {
  const source = element("p", "", "text-muted");
  const at = photoLink(photo.page, photo.url);
  source.append(photo.source, " · ", photo.bytes === null ? "size not recorded" : bytes(photo.bytes));
  if (photo.credit) source.append(" · ", photo.credit);
  if (photo.positionsWithheld) source.append(" · ", photo.positionsWithheld);
  source.append(" · ", link(at.text, at.href));
  const control = element("div", "", "mt-2");
  const status = element("p", "", "text-muted");
  status.ariaLive = "polite";
  if (draws.length) {
    const button = element("button", "Load photo", "border border-muted px-3 py-1");
    button.type = "button";
    button.onclick = async () => {
      button.disabled = true;
      status.textContent = "Loading photo…";
      try {
        const { img, check } = await loadPhoto(photo.url, photo);
        status.textContent = checkMessage(check, photo);
        if (check.ok) {
          for (const draw of draws) draw(img);
          status.append(" ", note);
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
