from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
KEYPOINTS = [
    "diabolo",
    "right_stick",
    "left_stick",
    "left_side_leg",
    "right_side_leg",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO pose prediction and export frame keypoints for the UI.")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "diabolo_points_pose_best.pt")
    parser.add_argument("--source", type=Path, default=ROOT / "reference_videos" / "train_video_15s.mp4")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "pose_predict" / "diabolo_pose_labels.json")
    parser.add_argument("--conf", type=float, default=0.10)
    parser.add_argument("--device", default="cpu", help="Use cpu, 0 for GPU, or omit/auto in Colab.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-det", type=int, default=1)
    parser.add_argument("--save-video", action="store_true", help="Also save an annotated prediction video.")
    parser.add_argument("--clean", action="store_true", help="Delete old output folder before prediction.")
    return parser.parse_args()


def video_meta(path: Path) -> dict[str, float | int]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise SystemExit(f"Could not open video: {path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    return {"fps": fps, "width": width, "height": height, "frames": frames}


def result_to_record(result, frame: int, width: int, height: int) -> dict | None:
    if result.keypoints is None or len(result.keypoints) == 0:
        return None
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return None

    best_index = int(boxes.conf.argmax().item()) if len(boxes.conf) else 0
    keypoints_xy = result.keypoints.xy[best_index].cpu().numpy()
    keypoints_conf = result.keypoints.conf[best_index].cpu().numpy() if result.keypoints.conf is not None else [1.0] * len(KEYPOINTS)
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


def main() -> None:
    args = parse_args()
    if not args.model.exists():
        raise SystemExit(f"Missing model: {args.model}")
    if not args.source.exists():
        raise SystemExit(f"Missing source video: {args.source}")

    if args.clean and args.output.parent.exists():
        shutil.rmtree(args.output.parent)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Install ultralytics first: python -m pip install ultralytics") from exc

    meta = video_meta(args.source)
    model = YOLO(str(args.model))
    records = []

    stream = model.predict(
        source=str(args.source),
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        max_det=args.max_det,
        stream=True,
        verbose=False,
        save=args.save_video,
        project=str(args.output.parent),
        name="preview",
        exist_ok=True,
    )
    for frame_index, result in enumerate(stream, start=1):
        record = result_to_record(result, frame_index, int(meta["width"]), int(meta["height"]))
        if record:
            records.append(record)

    payload = {
        "source": str(args.source),
        "model": str(args.model),
        "keypoints": KEYPOINTS,
        "fps": meta["fps"],
        "width": meta["width"],
        "height": meta["height"],
        "frames": meta["frames"],
        "detections": records,
    }
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {len(records)} pose detections to {args.output}")


if __name__ == "__main__":
    main()
