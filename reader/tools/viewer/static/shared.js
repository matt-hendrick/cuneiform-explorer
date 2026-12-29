// What the run viewer (app.js) and any page that shows a run over the source photo draw alike (IDEAS I-495): escaping,
// the confidence colours and their legend, the marks on a photo (face boxes, sign positions), and the check of a photo
// a browser received from its source. Plain JS with one namespace, ViewerShared, and no state, so another front end
// can import it as it is.
const ViewerShared = (() => {
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  // Confidence colour scale: sequential, pale amber (low) -> deep blue (high). Low confidence pops.
  const RAMP = [[0, [253, 231, 176]], [0.35, [246, 190, 120]], [0.6, [150, 190, 200]], [0.8, [70, 130, 180]], [1, [30, 70, 130]]];
  function confColor(c) {
    if (c == null) return "transparent";
    c = Math.max(0, Math.min(1, c));
    for (let i = 1; i < RAMP.length; i++) {
      if (c <= RAMP[i][0]) {
        const [a, ca] = RAMP[i - 1], [b, cb] = RAMP[i], t = (c - a) / (b - a);
        return `rgb(${ca.map((x, k) => Math.round(x + t * (cb[k] - x))).join(",")})`;
      }
    }
    return "rgb(30,70,130)";
  }
  const confInk = (c) => (c != null && c > 0.62 ? "#fff" : "#1f2328");
  const rampCss = `linear-gradient(90deg, ${[0, .2, .4, .6, .8, 1].map((c) => confColor(c)).join(",")})`;

  // The legend of the confidence colouring (beside the reading), and the note under a photo with sign positions.
  // Colours and legends are display decisions: they live here, never in data files.
  const confLegend = () => `<span title="each sign's background: the model's confidence in it">confidence 0 <span class="ramp" style="background:${rampCss}"></span> 1</span>`;
  const positionsNote = () => `<span><span class="ramp" style="background:${rampCss}"></span> sign positions: raw reader emissions, a dot per predicted sign at the grid cell where the reader emitted it (not calibrated to the photo; missed signs have no dot), colour = confidence</span>`;

  // The marks drawn over a photo, in the pixels of the image they are drawn on.
  // faces: {name: [x, y, w, h]}; paths: [{label, frame ("raw" | "photo"), pts: [{x, y, sign, conf}]}] of one face; r: a dot's radius
  const faceBoxes = (faces) => Object.entries(faces)
    .map(([n, [x, y, w, h]]) => `<rect class="facebox" x="${x}" y="${y}" width="${w}" height="${h}"><title>${n}</title></rect>`).join("");
  const signPaths = (paths, face, r) => paths.map((p, i) => {
    const pts = p.pts.map((q) => `${q.x},${q.y}`).join(" ");
    const dots = p.pts.map((q, k) => `<circle class="sign-pt" data-k="${k}" cx="${q.x}" cy="${q.y}" r="${r}" style="fill:${confColor(q.conf ?? 0)}"><title>${esc(q.sign)} ${q.conf ?? ""} · line ${esc(p.label)}</title></circle>`).join("");
    return `<g class="mpath" data-face="${face}" data-label="${esc(p.label)}"><polyline points="${pts}" class="line-path${i % 2 ? " alt" : ""}"/>${dots}<text x="${Math.max(2, (p.pts[0]?.x ?? 0) - 18)}" y="${p.pts[0]?.y ?? 0}" class="band-label">${esc(p.label)}</text></g>`;
  }).join("");

  // Is the photo a browser received the one the run read? (IDEAS I-495: photosrc.py's "browser" mode, where the
  // visitor's browser loads the photo from CDLI or eBL; the reference behaviour for any page that does so.)
  // rec: {read: [W, H] the size the run read, max_side: the long side the pipeline keeps that source's photos at (eBL
  //      2400; 0 = as served), sha256: of the bytes as the source served them, or null, cors: whether the source lets
  //      the browser read the bytes (photosrc.SOURCE_CORS)}
  // natural: [w, h], the received image's naturalWidth / naturalHeight; sha256: of the received bytes, or null when the
  //      browser could not read them.
  // Returns {ok, how ("sha256" | "size"), scale: [sx, sy] from read pixels to received pixels (null when not ok),
  // message}. The size received, brought down to max_side on its long side as the pipeline keeps it, must be the size
  // read to within a pixel (rounding); the marks then scale by received / read on each axis. No mark is drawn on a
  // photo that is not ok.
  function keptSize([w, h], maxSide) {
    const long = Math.max(w, h);
    if (!maxSide || long <= maxSide) return [w, h];
    const s = maxSide / long;
    return [Math.round(w * s), Math.round(h * s)];
  }
  function photoCheck(rec, natural, sha256) {
    const [W, H] = rec.read, [w, h] = natural;
    const changed = (why) => ({ ok: false, how: why, scale: null,
      message: `Photo changed at the source: ${why === "sha256" ? "its SHA-256 differs from the photo the run read" : `it is now ${w}×${h}, and the run read a ${W}×${H} photo${rec.max_side ? ` (kept at most ${rec.max_side} px on the long side)` : ""}`}. Positions would be off, so no face or sign position is drawn.` });
    if (!(w > 0 && h > 0)) return { ok: false, how: "size", scale: null, message: "The photo did not load, so nothing is drawn on it." };
    if (sha256 && rec.sha256 && sha256.toLowerCase() !== rec.sha256.toLowerCase()) return changed("sha256");
    const [kw, kh] = keptSize(natural, rec.max_side);
    if (Math.abs(kw - W) > 1 || Math.abs(kh - H) > 1) return changed("size");
    const how = sha256 && rec.sha256 ? "sha256" : "size";
    return { ok: true, how, scale: [w / W, h / H],
      message: how === "sha256" ? "The same photo as read (SHA-256 checked)."
        : `Checked by size only (${w}×${h}${w !== W || h !== H ? `, read at ${W}×${H}: positions scaled` : ""}): ${!rec.cors ? "the source does not let the browser read the photo's bytes" : !rec.sha256 ? "no SHA-256 of the photo as served was recorded" : "the browser could not read the photo's bytes"}.` };
  }

  return { esc, RAMP, confColor, confInk, rampCss, confLegend, positionsNote, faceBoxes, signPaths, keptSize, photoCheck };
})();
if (typeof module !== "undefined") module.exports = ViewerShared;
