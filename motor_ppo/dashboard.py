"""Local read-only live dashboard: python -m motor_ppo.dashboard --run outputs/ppo_after_imitation."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("outputs/ppo_after_imitation"))
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    run = args.run.resolve()
    if not run.is_dir(): parser.error("The run directory does not exist")
    template = Path(__file__).with_name("dashboard.html").read_bytes()
    swarm_template = Path(__file__).with_name('swarm.html').read_bytes()
    class Handler(SimpleHTTPRequestHandler):
        def do_GET(self):
            path=self.path.split('?')[0]
            if path in ("/", "/index.html",'/swarm.html','/compare.html','/robustness.html','/three_policy.html'):
                page=Path(__file__).with_name(path.lstrip('/') if path in ('/swarm.html','/compare.html','/robustness.html','/three_policy.html') else 'dashboard.html').read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers(); self.wfile.write(page)
            else:
                super().do_GET()
        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()
        def log_message(self, format, *args):
            pass
        def list_directory(self, path):
            self.send_error(403, "Directory browsing disabled")
            return None
    server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=str(run)))
    print(f"Dashboard: http://127.0.0.1:{args.port} | {run}", flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()


if __name__ == "__main__": main()
