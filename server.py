import json
import re
import sys
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_LABEL_DIR = ROOT / "runs" / "predict" / "diabolo" / "labels"


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript",
        ".css": "text/css",
        ".html": "text/html; charset=utf-8",
    }

    def do_GET(self):
        if self.path.split("?", 1)[0] == "/api/default-labels":
            self.send_default_labels()
            return
        super().do_GET()

    def send_default_labels(self):
        labels = []
        if DEFAULT_LABEL_DIR.exists():
            for path in sorted(DEFAULT_LABEL_DIR.glob("*.txt")):
                frame = frame_number_from_name(path.name)
                detection = parse_best_detection(path)
                if frame is None or detection is None:
                    continue
                labels.append({"frame": frame, "detection": detection})

        body = json.dumps({
            "labelDir": str(DEFAULT_LABEL_DIR.relative_to(ROOT)),
            "count": len(labels),
            "labels": labels,
        }).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def frame_number_from_name(name):
    stem = Path(name).stem
    match = re.search(r"(\d+)$", stem)
    return int(match.group(1)) if match else None


def parse_best_detection(path):
    best = None
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            values = [float(part) for part in parts]
        except ValueError:
            continue
        _, x, y, width, height, *rest = values
        confidence = rest[0] if rest else 1.0
        if best is None or confidence > best["confidence"]:
            best = {
                "x": x,
                "y": y,
                "width": width,
                "height": height,
                "confidence": confidence,
            }
    return best


if __name__ == "__main__":
    host = "127.0.0.1"
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print(f"Serving on http://{host}:{port}")
    ThreadingHTTPServer((host, port), Handler).serve_forever()
