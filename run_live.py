"""Start the live CCP:  python run_live.py

Opens http://localhost:8000 where you press Start, watch the models train, and then open the dashboard
that is built from that same run. Everything stays on this computer.
"""
import csv, io, json, sys, threading, traceback, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "live"))
try:
    import pandas as pd
    import pipeline as pl
except ImportError as err:
    sys.exit(f"A library is missing ({err.name}). Run this first:\n    pip install -r requirements.txt")

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
RESULTS = pl.OUT_DIR / "dashboard_data.json"
MAX_UPLOAD = 300 * 1024 * 1024


class Run:
    """The one training run of this server, and the list of events it has produced."""
    def __init__(self):
        self.lock, self.events, self.running, self.cancel, self.id = threading.Lock(), [], False, False, 0

    def emit(self, **e):
        if self.cancel:
            raise pl.Cancelled
        with self.lock:
            self.events.append(e)
        if e["type"] == "log":
            print("  ", e["text"], flush=True)

    def start(self, file, fast):
        with self.lock:
            if self.running:
                return False
            self.running, self.cancel, self.events, self.id = True, False, [], self.id + 1
        RESULTS.unlink(missing_ok=True)            # the dashboard must never show an older run
        threading.Thread(target=self.work, args=(file, fast), daemon=True).start()
        return True

    def work(self, file, fast):
        end = None
        try:
            pl.run_pipeline(self.emit, file, fast)
        except pl.Cancelled:
            end = {"type": "error", "text": "Training stopped."}
        except pl.DataError as err:
            end = {"type": "error", "text": str(err)}
        except Exception as err:
            traceback.print_exc()
            end = {"type": "error", "text": f"{type(err).__name__}: {err}"}
        with self.lock:
            if end:
                self.events.append(end)
            self.running = False


RUN = Run()


def csv_files():
    pl.DATA_DIR.mkdir(exist_ok=True)
    return sorted({p.name for p in pl.DATA_DIR.glob("*.csv")} | {"data.csv"}, key=lambda n: (n != "data.csv", n))


def page(template, data=""):
    """An HTML page with the run's data and the JavaScript files placed inside it."""
    d = ROOT / "dashboard"
    html = template.read_text(encoding="utf-8").replace("/*DATA*/", data.replace("</", "<\\/"))
    for mark, name in [("/*MODEL_JS*/", "meter_model.js"), ("/*THREE_JS*/", "three.bundle.js"), ("/*SCENE_JS*/", "scene3d.js")]:
        html = html.replace(mark, (d / name).read_text(encoding="utf-8"))
    return html


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, body, kind="application/json", code=200, name=None):
        if not isinstance(body, (str, bytes)):
            body = json.dumps(body)
        body = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if name:
            self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        """Only pages opened from this computer may talk to the server."""
        if self.headers.get("Host", "") in (f"localhost:{PORT}", f"127.0.0.1:{PORT}"):
            return True
        self.reply({"error": "Open this page as http://localhost:%d" % PORT}, code=403)
        return False

    def do_GET(self):
        if not self.local():
            return
        path, _, query = self.path.partition("?")
        if path == "/":
            self.reply(page(ROOT / "live" / "live.html"), "text/html")
        elif path == "/state":
            self.reply({"running": RUN.running, "run": RUN.id, "trained": RESULTS.exists() and not RUN.running, "files": csv_files()})
        elif path == "/events":
            since = int(query.split("=")[1]) if query.startswith("since=") and query[6:].isdigit() else 0
            with RUN.lock:
                self.reply({"run": RUN.id, "running": RUN.running, "events": RUN.events[since:]})
        elif path == "/dashboard":
            if RESULTS.exists() and not RUN.running:
                self.reply(page(ROOT / "dashboard" / "template.html", RESULTS.read_text(encoding="utf-8")), "text/html")
            else:
                self.send_response(302)
                self.send_header("Location", "/")
                self.end_headers()
        elif path == "/sample.csv" and (pl.OUT_DIR / "sample_new_meters.csv").exists():
            self.reply((pl.OUT_DIR / "sample_new_meters.csv").read_bytes(), "text/csv", name="sample_new_meters.csv")
        else:
            self.reply({"error": "Not found"}, code=404)

    def do_POST(self):
        if not self.local():
            return
        size = int(self.headers.get("Content-Length") or 0)
        if self.headers.get("X-CCP") != "1" or size > MAX_UPLOAD:      # the header blocks requests from other websites
            self.close_connection = True
            return self.reply({"error": "The file is too large (limit 300 MB)." if size > MAX_UPLOAD else "Not allowed"}, code=400)
        body = self.rfile.read(size)
        if self.path == "/start":
            want = json.loads(body or b"{}")
            if want.get("file") not in csv_files():
                return self.reply({"error": "Choose a CSV file from the data folder."}, code=400)
            ok = RUN.start(want["file"], bool(want.get("fast")))
            return self.reply({"ok": ok} if ok else {"error": "A run is already in progress."}, code=200 if ok else 409)
        if self.path == "/stop":
            RUN.cancel = True
            return self.reply({"ok": True})
        if self.path == "/score":
            if not RESULTS.exists() or RUN.running:
                return self.reply({"error": "Train the model first."}, code=409)
            try:
                raw = pd.read_csv(io.BytesIO(body), dtype={0: str})
                rows, notes = pl.score_table(raw, json.loads(RESULTS.read_text(encoding="utf-8")))
            except (pl.DataError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as err:
                return self.reply({"error": str(err)}, code=400)
            safe = lambda s: "'" + s if s[:1] in "=+-@\t" else s        # stops spreadsheet formulas hidden in an ID
            out = io.StringIO()
            w = csv.writer(out)
            w.writerow(["rank", "meter_id", "risk_score", "chance_of_theft", "recommendation", "reasons", "inspector_result"])
            for r in rows:
                w.writerow([r["rank"], safe(r["id"]), r["risk"], r["chance"], "Inspect" if r["visit"] else "No visit", r["reasons"], ""])
            return self.reply({"total": len(rows), "visits": sum(r["visit"] for r in rows), "rows": rows[:200], "notes": notes, "csv": out.getvalue()})
        self.reply({"error": "Not found"}, code=404)


if __name__ == "__main__":
    RESULTS.unlink(missing_ok=True)                # every session starts untrained
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        sys.exit(f"Port {PORT} is busy. Close the other window or run:  python run_live.py {PORT + 1}")
    print(f"\nPakistan Electricity Future is running at  http://localhost:{PORT}\nKeep this window open. Press Ctrl+C to stop.\n", flush=True)
    threading.Timer(0.8, lambda: webbrowser.open(f"http://localhost:{PORT}")).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        RUN.cancel = True
        print("Stopped.")
