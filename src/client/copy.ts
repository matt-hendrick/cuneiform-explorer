export function copyButton(button: HTMLButtonElement, text: () => string) {
  const label = button.textContent;
  let timer: number;
  button.onclick = async () => {
    window.clearTimeout(timer);
    try {
      await navigator.clipboard.writeText(text().trim());
      button.textContent = "Copied";
    } catch {
      button.textContent = "Copy unavailable";
    }
    timer = window.setTimeout(() => button.textContent = label, 2000);
  };
}

export function initCopy(): void {
  document.querySelectorAll<HTMLButtonElement>("[data-copy-citation]").forEach((button) => {
    copyButton(button, () => button.parentElement?.querySelector("[data-citation]")?.textContent ?? "");
  });
  const cite = document.querySelector<HTMLAnchorElement>("[data-cite-passage]");
  if (!cite) return;
  const initial = cite.href;
  // Native link actions (copy address, open in new tab) use href without firing click.
  const followFragment = () => {
    const line = /^#line-(\d+)$/.exec(location.hash)?.[1];
    // Preserve invalid line IDs so the passage resolver reports them instead of citing the first line.
    if (line !== undefined) citeLine(line);
    else cite.href = initial;
  };
  followFragment();
  window.addEventListener("hashchange", followFragment);
}

export function citeLine(line: string): void {
  const cite = document.querySelector<HTMLAnchorElement>("[data-cite-passage]");
  if (!cite) return;
  const url = new URL(cite.href);
  url.searchParams.set("from", line);
  url.searchParams.set("to", line);
  cite.href = url.href;
}
