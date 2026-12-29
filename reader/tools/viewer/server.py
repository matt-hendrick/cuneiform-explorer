"""Local run viewer: explorer (model output vs photo and gold), line review (accept/reject/edit),
results (reads of record and every run), and the registry dashboards of dash.py (corpus explorer,
text card, training, queue, ideas, findings; IDEAS I-246, I-333).

  uv run python tools/viewer/server.py [--port 8765] [--host 127.0.0.1] [--lite]

--lite (IDEAS I-333, for I-335's collaborator): the Explorer and Review only, from runs, images and (optional) gold;
no registry is built or read. Photos, in both: the local photo when it exists, else the source's photo (CDLI, eBL),
fetched once by this server into its cache (photosrc.py, IDEAS I-351).

Binds to 127.0.0.1 only by default. Reads runs/ and $CUNEIFORM_DATA; writes only corrections/
(and its caches in tools/viewer/.cache/, or $VIEWER_CACHE: the fetched photos among them).
No GPU and no torch: the viewer reads finished runs, it never runs a model.
"""

from __future__ import annotations

from typing import Any
import argparse
import contextlib
import hashlib
import json
import mimetypes
import os
import socket
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # belt and braces: nothing here should touch a GPU
sys.path.insert(0, str(Path(__file__).resolve().parent))
import viewer_core as V  # noqa: E402
import viewer_atf as VATF  # noqa: E402
import viewer_compare as VCMP  # noqa: E402
import viewer_edits as VE  # noqa: E402
import viewer_images as VI  # noqa: E402
import overview as OV  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"


class ViewerServer(ThreadingHTTPServer):
    """The viewer's HTTP server: it owns its port or does not start. http.server sets SO_REUSEADDR, which on Windows
    lets a second server bind a port another one is listening on, and the requests then go to either: on 2026-12-02 a
    viewer started on 8765 printed its banner while a forgotten lite viewer over an empty portable home (a
    GETTING_STARTED rehearsal) kept answering, so the page asked for /api/tablets/null. On Windows the port is taken
    exclusively (SO_EXCLUSIVEADDRUSE, no SO_REUSEADDR), so a busy port stops the start (main says so); elsewhere
    SO_REUSEADDR never lets two listeners share a port, and keeps a restart free of TIME_WAIT."""

    daemon_threads = True
    allow_reuse_address = not hasattr(socket, "SO_EXCLUSIVEADDRUSE")  # strict-ok: unused-member socketserver reads it

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


# /api/<view>/<run>/<pid>: one tablet of a run (the ATF edition, IDEAS I-239, is fetched when its panel opens)
PER_TABLET = {"tablet": V.tablet_view, "atf": VATF.tablet_atf, "overlay": VI.overlay, "corrections": VE.load_correction}


def missing(e: BaseException) -> str:
    """A 404's message: what was not found (a run, a tablet, a file), so the page can say it."""
    what = getattr(e, "filename", None) or (e.args[0] if e.args else "")
    return f"not found: {what}" if what else "not found"


class Handler(BaseHTTPRequestHandler):
    server_version = "cuneiform-viewer/0.1"  # strict-ok: unused-member http.server's hook

    def log_message(self, format, *args):  # noqa: A002 (the base class's parameter name)
        if os.environ.get("VIEWER_LOG", ""):
            super().log_message(format, *args)

    # -------------------------------------------------------------- helpers
    def _send(self, code: int, body: bytes, ctype: str, extra: dict[str, Any] | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8",
                   {"Cache-Control": "no-store"})

    def _err(self, code, msg):
        self._json({"error": msg}, code)

    # -------------------------------------------------------------- routes
    def do_GET(self):
        u = urlparse(self.path)
        parts = [unquote(p) for p in u.path.split("/") if p]
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        self._rawq = u.query
        try:
            if V.LITE:
                self._route_get(parts, q)
            else:
                self._route_full_get(parts, q)
        except V.PhotoUnavailable as e:    # the source's photo could not be had: the page says why (IDEAS I-351)
            self._err(502, str(e))
        except (FileNotFoundError, KeyError) as e:
            self._err(404, missing(e))
        except ValueError as e:
            self._err(400, str(e))
        except RuntimeError as e:          # a failure that says what is wrong (the page shows it)
            traceback.print_exc()
            self._err(500, str(e))
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            self._err(500, "server error")

    do_HEAD = do_GET  # strict-ok: unused-member http.server's hook

    def _route_full_get(self, parts, q):
        import regstore as RS

        status = parts == ["api", "status"]     # a progress poll is not a page being served
        if not status:
            RS.request_started()
        try:
            self._route_get(parts, q)
        except RS.Building as b:
            self._json({"building": b.info}, 202)
        except RS.Unavailable as e:
            self._err(503, str(e))
        finally:
            if not status:
                RS.request_ended()

    def _route_get(self, parts, q):
        if not parts:
            return self._static("index.html")
        if parts[0] == "static" and len(parts) == 2:
            return self._static(V.safe(parts[1]))
        if parts[0] == "api":
            r = parts[1:]
            if r == ["config"]:             # which tabs this server serves (app.js hides the others)
                return self._json({"lite": V.LITE, "groups": LITE_GROUPS if V.LITE else None})
            if V.LITE and (r[:1] in (["dash"], ["overview"], ["bench"], ["status"])):
                return self._err(404, "not served by a lite viewer (server.py --lite): runs, images and gold only")
            if r == ["runs"]:
                return self._json({"runs": V.list_runs(),
                                   "data": str(V.DATA), "runs_dir": str(V.RUNS), "corrections": str(V.CORR)})
            if r[:1] == ["tablets"] and len(r) == 2:
                # issues and kind of text per tablet from the registry (cuneiform.registry.database); "registry" says if it is
                # unreadable, still building (the list is sent at once), or off (a lite viewer)
                if V.LITE:
                    return self._json({"run": r[1], "tablets": V.list_tablets(r[1]), "registry": {
                        "available": False, "lite": True,
                        "message": "lite viewer: no registry, so no issue or kind-of-text filters"}})
                import registry as REG

                rows, reg = REG.annotate(V.list_tablets(r[1]))
                return self._json({"run": r[1], "tablets": rows, "registry": reg})
            if len(r) == 3 and r[0] in PER_TABLET:      # /api/<view>/<run>/<pid>
                return self._json(PER_TABLET[r[0]](r[1], r[2]))
            if r[:1] == ["compare"] and len(r) == 4:
                return self._json(VCMP.compare_tablet(r[1], r[2], r[3]))
            if r == ["overview"]:
                # ?best=1: compute only each evaluation set's best run now; the others when asked for
                # &runs=a,b: also compute these (the rows the page shows), not every pending run
                only = set(filter(None, q.get("runs", "").split(",")))
                return self._json(OV.overview(refresh=q.get("refresh") == "1", best_only=q.get("best") == "1", also=only))
            if r[:1] == ["progress"] and len(r) == 2:
                return self._json(VE.progress(r[1]))
            if r[:1] == ["dash"]:
                return self._dash(r[1:], q)
            if r == ["status"]:             # the registry store: generation, ready tables, the build's progress
                import dash as DASH

                return self._json({"registry": DASH.STORE.info(), **({"tablet_list": DASH.list_store().info()} if DASH.list_store() is not DASH.STORE else {})})
            if r == ["bench"]:              # the pages' parameters for tools/viewer/bench.py
                return self._json(bench_params())
            if r == ["vocab"]:
                return self._json({"vocab": VE.vocab()})
            if r[:1] == ["export"] and len(r) == 2:
                run, _, ext = r[1].rpartition(".")
                if ext not in ("atf", "jsonl"):
                    raise ValueError("export .atf or .jsonl")
                body = VE.export(run, ext).encode("utf-8")
                fn = f"{V.safe(run)}_reviewed.{ext}"
                return self._send(200, body, "text/plain; charset=utf-8",
                                  {"Content-Disposition": f'inline; filename="{fn}"', "Cache-Control": "no-store"})
        if parts[0] == "img" and len(parts) >= 3:
            if parts[1] == "photo" and len(parts) == 3:
                # the local photo, else the source's, fetched once into the viewer's cache (viewer_core.photo_file,
                # photosrc.py: one rule for the full and the lite viewer, IDEAS I-351)
                # ?v=: only the version the page's marks were proven on (viewer_images.photo_bytes, I-705)
                _p, body = VI.photo_bytes(V.safe(parts[2].removesuffix(".jpg")), q.get("v"))
                return self._send(200, body, "image/jpeg",
                                  {"Cache-Control": "max-age=3600" if q.get("v") else "no-cache"})
            if parts[1] == "face" and len(parts) == 4:
                pid, face = V.safe(parts[2]), V.safe(parts[3].removesuffix(".jpg"))
                body, w, h = VI.face_jpeg(pid, face, q.get("src", "seg"), q.get("v"))
                return self._send(200, body, "image/jpeg", {"Cache-Control": "max-age=3600" if q.get("v") else "no-cache",
                                                            "X-Orig-Size": f"{w}x{h}"})
        raise FileNotFoundError(self.path)

    def _dash(self, r, q):
        """The dashboards (dash.py, IDEAS I-246): corpus explorer, tablet lookup, headlines, work, curves, ideas,
        findings (I-304)."""
        import dash as DASH
        import dash_reports as DR
        import dash_tablets as DT
        import training as TR

        raw = self._rawq
        if r == ["meta"]:
            return self._json(DASH.meta())
        if r == ["pivot"]:
            return self._json(DASH.pivot(raw, refresh=q.get("refresh") == "1"))
        if r == ["values"]:
            return self._json(DASH.values(raw))
        if r == ["tablets"]:
            return self._json(DASH.tablets(raw))
        if r == ["tablets.csv"]:
            return self._send(200, DASH.tablets_csv(raw).encode("utf-8"), "text/csv; charset=utf-8",
                              {"Content-Disposition": 'attachment; filename="corpus_texts.csv"', "Cache-Control": "no-store"})
        if r == ["lookup"]:
            return self._json(DT.lookup(q.get("q", "")))
        if r[:1] == ["tablet"] and len(r) == 2:
            return self._json(DT.tablet_card(r[1]))
        if r[:1] == ["photo"] and len(r) == 4:       # /api/dash/photo/<source>/<kind>/<id>.jpg (a thumbnail)
            return self._send(200, DT.thumb(DT.photo_file(r[1], r[2], r[3].removesuffix(".jpg")),
                                              int(q.get("side", 360))), "image/jpeg", {"Cache-Control": "max-age=3600"})
        if r[:1] == ["crop"] and len(r) == 3:        # /api/dash/crop/<set>/<file>
            return self._send(200, DT.thumb(DT.crop_file(r[1], r[2]), int(q.get("side", 240))), "image/jpeg",
                              {"Cache-Control": "max-age=3600"})
        if r == ["headlines"]:
            return self._json(DR.headlines())
        if r == ["work"]:
            return self._json(DR.work(refresh=q.get("refresh") == "1"))
        if r == ["curves"]:
            ms = [m for m in q.get("models", "").split(",") if m]
            return self._json(TR.curves(ms) if ms else TR.curve_models())
        if r == ["ideas"]:
            return self._json(DR.ideas())
        if r[:1] == ["idea"] and len(r) == 2:
            return self._json(DR.idea_text(r[1]))
        if r == ["findings"]:
            return self._json(DR.findings())
        if r[:1] == ["finding"] and len(r) == 2:      # /api/dash/finding/<F-NNNN or a reference such as §86 item 12>
            return self._json(DR.finding_text(r[1]))
        raise FileNotFoundError("/".join(r))

    def _static(self, name):
        p = STATIC / name
        if not p.is_file():
            raise FileNotFoundError(name)
        ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype.endswith("javascript"):
            ctype += "; charset=utf-8"
        self._send(200, p.read_bytes(), ctype, {"Cache-Control": "no-cache"})

    def do_POST(self):  # strict-ok: unused-member http.server's hook
        parts = [unquote(p) for p in urlparse(self.path).path.split("/") if p]
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 1_000_000:
                raise ValueError("body too large")
            body = json.loads(self.rfile.read(n) or b"{}")
            if parts[:2] == ["api", "corrections"] and len(parts) == 4:
                doc = VE.save_line(parts[2], parts[3], str(body.get("key", "")), body.get("action"),
                                  corrected=body.get("corrected"), reviewer=str(body.get("reviewer") or "")[:80],
                                  after=body.get("after"), surface=body.get("surface"))
                return self._json(doc)
            self._err(404, "not found")
        except (FileNotFoundError, KeyError) as e:
            self._err(404, missing(e))
        except ValueError as e:
            self._err(400, str(e))
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            self._err(500, "server error")


LITE_GROUPS = ["explore"]       # the tabs of a lite viewer (app.js GROUPS)


def bench_params() -> dict[str, Any]:
    """A run, a tablet, a model and a corpus id for tools/viewer/bench.py: the run the Explorer opens first
    (the current run of the first current set, Ur III first: app.js pickDefaultRun) and its first tablet."""
    runs = V.list_runs()
    cur = [r for r in runs if r.get("best") and not r.get("archived")]
    run = (next((r for r in cur if r.get("set") == "ur3-t150"), None) or (cur or runs or [{}])[0]).get("run")
    pid = (V.list_tablets(run) or [{}])[0].get("pid") if run else None
    return {"run": run, "pid": pid, "model": run.split(".")[1] if run and run.count(".") >= 1 else None, "tablet": pid}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("VIEWER_PORT", "8765")))
    ap.add_argument("--lite", action="store_true", help="Explorer and Review only: runs, images, gold; no registry")
    a = ap.parse_args()
    V.LITE = a.lite
    # the run scan survives a restart (viewer_core.SCAN_FILE), next to the runs table's metric cache
    V.SCAN_FILE = OV.CACHE.parent / f"runscan-{hashlib.sha1(str(V.RUNS).encode()).hexdigest()[:10]}.json"
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        print("warning: binding beyond localhost; the viewer has no authentication", file=sys.stderr)
    try:
        httpd = ViewerServer((a.host, a.port), Handler)
    except OSError as e:            # the port is taken (another viewer, often a forgotten one): say so and stop
        print(f"cannot serve on {a.host}:{a.port}: {e.strerror or e}\n  another server (often an earlier viewer) "
              "holds the port: stop it, or start this one with --port N", file=sys.stderr, flush=True)
        return 2
    host = f"[{a.host}]" if ":" in a.host else a.host
    print(f"\n  Cuneiform viewer:  http://{host}:{a.port}/\n", flush=True)
    print(f"  data {V.DATA}\n  runs {V.RUNS}\n  corrections {V.CORR}\n"
          f"  photos: local first, else fetched from their source into {V.PH.CACHE}\n"
          + ("  lite: Explorer and Review only, no registry\n" if V.LITE else "  registry: built in the background\n")
          + "  (Ctrl+C to stop)", flush=True)
    # The run list scans every runs/<run>/tablets dir (~4 s for ~200 runs on Windows); do it now, in the
    # background, so the first page load finds it cached (viewer_core._RUN_SCAN).
    threading.Thread(target=V.list_runs, daemon=True).start()
    # The registry tables of the pages, cheapest first, the corpus last (regstore.WARM): a page asks for what it needs
    # and is answered 202 with the progress until it is built (IDEAS I-333)
    if not V.LITE:
        import dash as DASH
        import registry as REG
        import regstore as RS

        ls = DASH.list_store()
        if ls is not DASH.STORE:            # the tablet list's tables come from this checkout's benchmark files
            ls.start(warm=list(REG.NEED))
        DASH.STORE.start(warm=[t for t in [*RS.WARM, *DASH.STORE.extra] if ls is DASH.STORE or t not in REG.NEED])
    with contextlib.suppress(KeyboardInterrupt):
        httpd.serve_forever()
    return None


if __name__ == "__main__":
    sys.exit(main())
