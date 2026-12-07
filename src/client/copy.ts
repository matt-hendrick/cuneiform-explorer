// The "Copy the citation" button.
export function initCopy(): void {
  document.querySelectorAll<HTMLButtonElement>("[data-copy-citation]").forEach((button) => {
    const text = button.parentElement?.querySelector("[data-citation]")?.textContent ?? "";
    button.addEventListener("click", () => {
      void navigator.clipboard.writeText(text.trim()).then(() => {
        button.textContent = "Copied";
        setTimeout(() => (button.textContent = "Copy the citation"), 2000);
      });
    });
  });
}
