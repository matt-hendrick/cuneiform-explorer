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
  cite.onclick = () => {
    const line = document.querySelector<HTMLElement>(".line[data-selected]")?.dataset.line ?? /^#line-(\d+)$/.exec(location.hash)?.[1];
    const url = new URL(initial);
    if (line) {
      url.searchParams.set("from", line);
      url.searchParams.set("to", line);
    }
    cite.href = url.href;
  };
}
