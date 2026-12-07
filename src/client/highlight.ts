// Lighting a line's signs at once in the text and on the photo: what the tablet view and the photo overlay share.

const textLine = (line: number) => document.querySelector<HTMLElement>(`.line[data-line="${line}"]`);

export function clear(): void {
  document.querySelectorAll(".lit, .lit-line").forEach((el) => el.classList.remove("lit", "lit-line"));
  document.querySelectorAll(".overlay.focused").forEach((el) => el.classList.remove("focused"));
}

/** Lights the signs SIGNS (indices) of LINE, or the whole line when SIGNS is null. */
export function light(line: number, signs: number[] | null): void {
  clear();
  const row = textLine(line);
  const all = signs === null;
  if (all) row?.classList.add("lit-line");
  const want = new Set(signs ?? []);
  row?.querySelectorAll<HTMLElement>(".tok").forEach((tok) => {
    const mine = (tok.dataset.signs ?? "").split(",").map(Number);
    if (!all && mine.some((i) => want.has(i))) tok.classList.add("lit");
  });
  document.querySelectorAll<SVGElement>(`.dot[data-line="${line}"]`).forEach((dot) => {
    if (all || want.has(Number(dot.dataset.i))) dot.classList.add("lit");
  });
  document.querySelectorAll(`.path[data-line="${line}"]`).forEach((p) => p.classList.add("lit"));
  document.querySelectorAll(".overlay").forEach((el) => el.classList.add("focused"));
}
