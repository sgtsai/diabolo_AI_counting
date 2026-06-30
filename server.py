import json
import re
import sys
import tempfile
import time
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_LABEL_DIR = ROOT / "runs" / "predict" / "diabolo" / "labels"
DEFAULT_POSE_JSON = ROOT / "runs" / "pose_predict" / "diabolo_pose_labels.json"
POSE_MODEL = ROOT / "models" / "diabolo_points_pose_best.pt"
UPLOAD_DIR = ROOT / "uploads"
KEYPOINTS = ["diabolo", "right_stick", "left_stick", "left_side_leg", "right_side_leg"]
POSE_MODEL_CACHE = None


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript",
        ".css": "text/css",
        ".html": "text/html; charset=utf-8",
    }

    def do_GET(self):
        if self.path.split("?", 1)[0] == "/api/default-pose-labels":
            self.send_default_pose_labels()
            return
        if self.path.split("?", 1)[0] == "/api/default-labels":
            self.send_default_labels()
            return
        super().do_GET()

    def do_POST(self):
        if self.path.split("?", 1)[0] == "/api/analyze-video":
            self.analyze_video()
            return
        self.send_json({"error": "Unknown endpoint"}, HTTPStatus.NOT_FOUND)

    def analyze_video(self):
        if not POSE_MODEL.exists():
            self.send_json({"error": f"Missing model: {POSE_MODEL.relative_to(ROOT)}"}, HTTPStatus.NOT_FOUND)
            return
        try:
            filename, video_bytes = self.read_multipart_video()
            if not video_bytes:
                self.send_json({"error": "No video file uploaded."}, HTTPStatus.BAD_REQUEST)
                return
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            safe_name = safe_filename(filename or "uploaded_video.mp4")
            video_path = UPLOAD_DIR / safe_name
            video_path.write_bytes(video_bytes)
            started = time.perf_counter()
            payload = run_pose_inference(video_path)
            payload["source"] = safe_name
            payload["displaySource"] = filename or safe_name
            payload["elapsedSeconds"] = round(time.perf_counter() - started, 3)
            DEFAULT_POSE_JSON.parent.mkdir(parents=True, exist_ok=True)
            DEFAULT_POSE_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            self.send_json(payload)
        except Exception as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def read_multipart_video(self):
        content_type = self.headers.get("Content-Type", "")
        match = re.search(r"boundary=(.+)", content_type)
        if not match:
            raise ValueError("Expected multipart/form-data upload.")
        boundary = match.group(1).strip('"').encode("utf-8")
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        delimiter = b"--" + boundary
        for part in body.split(delimiter):
            if b"Content-Disposition:" not in part:
                continue
            header, _, data = part.partition(b"\r\n\r\n")
            if not data:
                continue
            disposition = header.decode("utf-8", errors="ignore")
            if 'name="video"' not in disposition:
                continue
            filename_match = re.search(r'filename="([^"]*)"', disposition)
            filename = filename_match.group(1) if filename_match else "uploaded_video.mp4"
            data = data.rstrip(b"\r\n")
            if data.endswith(b"--"):
                data = data[:-2]
            return filename, data
        return None, b""

    def send_default_pose_labels(self):
        if not DEFAULT_POSE_JSON.exists():
            self.send_json({"error": f"Missing {DEFAULT_POSE_JSON.relative_to(ROOT)}"}, HTTPStatus.NOT_FOUND)
            return
        try:
            payload = json.loads(DEFAULT_POSE_JSON.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            self.send_json({"error": f"Invalid pose JSON: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        self.send_json(payload)

    def send_default_labels(self):
        labels = []
        if DEFAULT_LABEL_DIR.exists():
            for path in sorted(DEFAULT_LABEL_DIR.glob("*.txt")):
                frame = frame_number_from_name(path.name)
                detection = parse_best_detection(path)
                if frame is None or detection is None:
                    continue
                labels.append({"frame": frame, "detection": detection})

        self.send_json({
            "labelDir": str(DEFAULT_LABEL_DIR.relative_to(ROOT)),
            "count": len(labels),
            "labels": labels,
        })

    def send_json(self, payload, status=HTTPStatus.OK):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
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


def safe_filename(name):
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name)
    return cleaned or "uploaded_video.mp4"


def run_pose_inference(video_path):
    global POSE_MODEL_CACHE
    try:
        import cv2
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install dependencies first: python -m pip install ultralytics opencv-python") from exc

    if POSE_MODEL_CACHE is None:
        POSE_MODEL_CACHE = YOLO(str(POSE_MODEL))

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open uploaded video: {video_path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()

    detections = []
    stream = POSE_MODEL_CACHE.predict(
        source=str(video_path),
        conf=0.10,
        imgsz=640,
        device="cpu",
        max_det=1,
        stream=True,
        verbose=False,
    )
    for frame_index, result in enumerate(stream, start=1):
        record = pose_result_to_record(result, frame_index, width, height)
        if record:
            detections.append(record)

    return {
        "source": str(video_path),
        "model": str(POSE_MODEL.relative_to(ROOT)),
        "keypoints": KEYPOINTS,
        "fps": fps,
        "width": width,
        "height": height,
        "frames": frame_count,
        "detections": detections,
    }


def pose_result_to_record(result, frame, width, height):
    if result.keypoints is None or len(result.keypoints) == 0:
        return None
    if result.boxes is None or len(result.boxes) == 0:
        return None

    boxes = result.boxes
    best_index = int(boxes.conf.argmax().item()) if len(boxes.conf) else 0
    keypoints_xy = result.keypoints.xy[best_index].cpu().numpy()
    if result.keypoints.conf is not None:
        keypoints_conf = result.keypoints.conf[best_index].cpu().numpy()
    else:
        keypoints_conf = [1.0] * len(KEYPOINTS)
    box = boxes.xywhn[best_index].cpu().numpy().tolist()
    confidence = float(boxes.conf[best_index].item()) if len(boxes.conf) else 1.0

    points = {}
    for idx, name in enumerate(KEYPOINTS):
        if idx >= len(keypoints_xy):
            continue
        x, y = keypoints_xy[idx]
        points[name] = {
            "x": float(x) / width,
            "y": float(y) / height,
            "confidence": float(keypoints_conf[idx]),
        }
    if len(points) != len(KEYPOINTS):
        return None
    return {
        "frame": frame,
        "confidence": confidence,
        "box": {
            "x": float(box[0]),
            "y": float(box[1]),
            "width": float(box[2]),
            "height": float(box[3]),
        },
        "points": points,
    }


if __name__ == "__main__":
    host = "127.0.0.1"
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print(f"Serving on http://{host}:{port}")
    ThreadingHTTPServer((host, port), Handler).serve_forever()
