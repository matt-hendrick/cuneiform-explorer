// Pan the original photograph and overlay together. A strip uses photo coordinates
// throughout, including for rotated faces and lines running over several rows.
// Shared by the tablet page and the browser Reader: no release or page-specific concerns here.
export interface Region {
  x: number;
  y: number;
  width: number;
  height: number;
}

export function photoView(fig: HTMLElement, img: HTMLImageElement) {
  const stage = fig.querySelector<HTMLElement>(".stage")!;
  const plane = document.createElement("div");
  plane.className = "plane";
  img.draggable = false;
  plane.append(img);
  stage.replaceChildren(plane);
  stage.dataset.ready = "";
  stage.tabIndex = 0;
  stage.role = "group";
  stage.ariaLabel = "Tablet photo. Use arrow keys to pan when zoomed.";
  const w = img.naturalWidth;
  const h = img.naturalHeight;
  const zoomIn = fig.querySelector<HTMLButtonElement>("[data-in]")!;
  const zoomOut = fig.querySelector<HTMLButtonElement>("[data-out]")!;
  fig.querySelector<HTMLElement>("[data-tools]")!.hidden = false;
  let region: Region | undefined;
  let face: Region | undefined;
  let scale = 1;
  let inStrip = false;
  // The tablet page keeps its view for the page's life; the Reader replaces it with each reading.
  const listeners = new AbortController();
  const { signal } = listeners;

  function center() {
    return {
      x: stage.scrollWidth <= stage.clientWidth ? w / 2 : (stage.scrollLeft + stage.clientWidth / 2) / scale,
      y: stage.scrollHeight <= stage.clientHeight ? h / 2 : (stage.scrollTop + stage.clientHeight / 2) / scale,
    };
  }

  function render(next: number, point: { x: number; y: number }) {
    const fit = Math.min(stage.offsetWidth / w, stage.offsetHeight / h);
    const max = Math.max(4, fit * 8);
    scale = Math.min(max, Math.max(fit, next));
    plane.style.width = `${w * scale}px`;
    plane.style.height = `${h * scale}px`;
    stage.scrollLeft = point.x * scale - stage.clientWidth / 2;
    stage.scrollTop = point.y * scale - stage.clientHeight / 2;
    stage.toggleAttribute("data-zoom", scale > fit);
    plane.style.setProperty("--radius", String(5 / scale));
    zoomIn.disabled = scale >= max;
    zoomOut.disabled = scale <= fit;
  }

  function full() {
    face = undefined;
    inStrip = false;
    stage.style.width = "";
    stage.style.height = "";
    render(0, { x: w / 2, y: h / 2 });
  }

  function focusLine() {
    face = undefined;
    if (!region) return;
    inStrip = true;
    stage.style.width = "100%";
    const height = Math.max(160, stage.offsetWidth * region.height / region.width);
    stage.style.height = `min(54vh, ${height}px)`;
    // Leave room for native scrollbars, including on Windows.
    render(Math.min((stage.offsetWidth - 20) / region.width, (stage.offsetHeight - 20) / region.height), region);
  }

  zoomIn.onclick = () => { render(scale * 1.6, center()); };
  zoomOut.onclick = () => {
    if (scale / 1.6 <= Math.min(stage.offsetWidth / w, stage.offsetHeight / h)) full();
    else render(scale / 1.6, center());
  };
  fig.querySelector<HTMLButtonElement>("[data-fit]")!.onclick = full;
  function fitFace(box: Region) {
    full();
    face = box;
    render(Math.min(stage.clientWidth / box.width, stage.clientHeight / box.height) * 0.96, box);
  }
  function refit() {
    if (face) fitFace(face);
    else if (inStrip) focusLine();
    else full();
  }
  window.addEventListener("resize", refit, { signal });
  full();

  // Touch and keyboard panning are native. Capture a mouse only after movement
  // so a stationary press on a dot still activates that sign.
  stage.addEventListener("pointerdown", (event) => {
    if (event.pointerType !== "mouse" || event.button !== 0 || !stage.hasAttribute("data-zoom")) return;
    const left = stage.scrollLeft, top = stage.scrollTop;
    const drag = (e: PointerEvent) => {
      const dx = e.clientX - event.clientX, dy = e.clientY - event.clientY;
      if (e.pointerId !== event.pointerId) return;
      if (!stage.hasPointerCapture(event.pointerId) && Math.hypot(dx, dy) < 4) return;
      stage.setPointerCapture(event.pointerId);
      stage.scrollTo(left - dx, top - dy);
    };
    window.addEventListener("pointermove", drag);
    const stop = () => {
      window.removeEventListener("pointermove", drag);
      window.removeEventListener("pointercancel", stop);
      window.removeEventListener("pointerup", stop);
    };
    window.addEventListener("pointercancel", stop);
    window.addEventListener("pointerup", stop);
  }, { signal });

  // Keep a manual zoom, but bring a selection that lies outside the visible part of the photo into view by the
  // shortest pan: a single lit sign, else the line's region (its center when the region is larger than the view).
  function reveal(line: Region) {
    if (!stage.hasAttribute("data-zoom")) return;
    const dots = plane.querySelectorAll<SVGCircleElement>(".dot.lit");
    const dot = dots.length === 1 ? dots[0]! : null;
    const box = dot ? { x: dot.cx.baseVal.value, y: dot.cy.baseVal.value, width: 0, height: 0 } : line;
    const shift = (center: number, size: number, scroll: number, view: number) => {
      const margin = Math.min(24, view / 4);
      const half = size * scale <= view - 2 * margin ? size * scale / 2 : 0;
      const start = center * scale - half - scroll, end = center * scale + half - scroll;
      return start < margin ? start - margin : end > view - margin ? end - view + margin : 0;
    };
    const dx = shift(box.x, box.width, stage.scrollLeft, stage.clientWidth);
    const dy = shift(box.y, box.height, stage.scrollTop, stage.clientHeight);
    if (!dx && !dy) return;
    face = undefined;
    stage.scrollLeft += dx;
    stage.scrollTop += dy;
  }

  return {
    plane,
    full,
    focusFace(box: Region, focus = true) {
      fitFace(box);
      if (focus) stage.focus({ preventScroll: true });
    },
    select(line: Region, focus: boolean) {
      region = line;
      if (focus || inStrip) focusLine();
      else reveal(line);
    },
    /** Fits the view to a stage whose size changed without a window resize (the Reader's pinned photo). */
    refit,
    /** Removes the window and stage listeners (the Reader, when its reading changes). */
    dispose() {
      listeners.abort();
    },
  };
}
