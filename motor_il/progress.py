"""Local read-only telemetry for RPM-aware runs."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.partition("?")[0]
        allowed = {f"/{run}/{file}.json" for run in ("rpm_il", "rpm_il_protected",
                   "rpm_smooth_protected", "rpm_il_protected/performance", "rpm_il_protected/robustness")
                   for file in ("status", "metrics", "best", "test", "pipeline")}
        if path == "/":
            source = Path(__file__).with_name("progress.html")
        elif path in allowed:
            source = Path("outputs")/path[1:]
        else:
            self.send_error(404)
            return
        try:
            body = source.read_bytes()
        except FileNotFoundError:
            body = b"null"
        self.send_response(200)
        self.send_header("Content-Type", "application/json" if path != "/" else "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1",8770),Handler).serve_forever()
