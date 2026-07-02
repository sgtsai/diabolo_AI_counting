from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np

from auto_label_video_points import find_diabolo


COCO_KPTS = {
    "left_hip": 11,
    "right_hip": 12,
    "left_knee": 13,
    "right_knee": 14,
    "left_ankle": 15,
    "right_ankle": 16,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test automatic diabolo + knee-center detection on a video.")
    parser.add_argument("--video", type=Path, default=Path("reference_videos/test_auto_label.mp4"))
    parser.add_argument("--model", default="models/pretrained/yolo11n-pose.pt")
    parser.add_argument("--out", type=Path, default=Path("runs/auto_label_test/knee_diabolo_auto"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--preview-every", type=int, default=10)
    parser.add_argument("--hue", type=int, default=92)
    parser.add_argument("--hue-window", type=int, default=18)
    parser.add_argument("--sat-min", type=int, default=65)
    parser.add_argument("--val-min", type=int, default=45)
    parser.add_argument("--min-area", type=int, default=50)
    parser.add_argument("--max-area", type=int, default=9000)
    parser.add_argument("--motion-threshold", type=int, default=0)
    return parser.parse_args()


def choose_player(result, width: int, height: int):
    if result.boxes is None or len(result.boxes) == 0 or result.keypoints is None:
        return None
    boxes = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    kpts_xy = result.keypoints.xy.cpu().numpy()
    kpts_conf = result.keypoints.conf.cpu().numpy() if result.keypoints.conf is not None else None
    best = None
    for idx, box in enumerate(boxes):
        x1, y1, x2, y2 = box
        area = max(0, x2 - x1) * max(0, y2 - y1)
        center_y = (y1 + y2) / 2 / height
        center_x = (x1 + x2) / 2 / width
        centered = 1.0 - min(1.0, abs(center_x - 0.5) * 1.6)
        lower = 0.5 + center_y
        score = area * (0.5 + centered) * lower * float(confs[idx])
        if best is None or score > best[0]:
            best = (score, idx, kpts_xy[idx], None if kpts_conf is None else kpts_conf[idx], float(confs[idx]))
    return best


def point_from_kpts(kpts_xy, kpts_conf, name: str, width: int, height: int):
    idx = COCO_KPTS[name]
    x, y = kpts_xy[idx]
    conf = 1.0 if kpts_conf is None else float(kpts_conf[idx])
    return {"x": float(x), "y": float(y), "xn": float(x) / width, "yn": float(y) / height, "confidence": conf}


def draw_preview(image, row, path: Path):
    canvas = image.copy()
    h, w = canvas.shape[:2]
    if row.get("diabolo_found"):
        x, y = int(row["diabolo_x"]), int(row["diabolo_y"])
        cv2.circle(canvas, (x, y), 6, (0, 255, 255), -1)
        cv2.putText(canvas, "diabolo", (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
    if row.get("knees_found"):
        lx, ly = int(row["left_knee_x"]), int(row["left_knee_y"])
        rx, ry = int(row["right_knee_x"]), int(row["right_knee_y"])
        cx = int(row["knee_center_x"])
        cv2.circle(canvas, (lx, ly), 6, (0, 255, 0), -1)
        cv2.circle(canvas, (rx, ry), 6, (255, 0, 255), -1)
        cv2.line(canvas, (cx, 0), (cx, h), (0, 0, 255), 2)
        cv2.putText(canvas, "knee center", (min(w - 120, cx + 5), 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    cv2.imwrite(str(path), canvas)


def stdev(values):
    if len(values) < 2:
        return 0.0
    avg = sum(values) / len(values)
    return math.sqrt(sum((v - avg) ** 2 for v in values) / (len(values) - 1))


def main() -> None:
    args = parse_args()
    if args.out.exists():
        shutil.rmtree(args.out)
    preview_dir = args.out / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    model = YOLO(args.model)
    pose_stream = model.predict(
        source=str(args.video),
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        stream=True,
        verbose=False,
        classes=[0],
    )

    cap = cv2.VideoCapture(str(args.video))
    previous_gray = None
    previous_center = None
    rows = []
    for frame_id, result in enumerate(pose_stream, start=1):
        ok, image = cap.read()
        if not ok:
            break

        found, gray, _ = find_diabolo(image, args, previous_gray, previous_center)
        previous_gray = gray
        row = {
            "frame": frame_id,
            "diabolo_found": False,
            "knees_found": False,
        }
        if found is not None:
            _, _x, _y, _w, _h, cx, cy, area = found
            previous_center = (cx, cy)
            row.update({"diabolo_found": True, "diabolo_x": cx, "diabolo_y": cy, "diabolo_area": area})

        player = choose_player(result, width, height)
        if player is not None:
            _score, _idx, kpts_xy, kpts_conf, person_conf = player
            left_knee = point_from_kpts(kpts_xy, kpts_conf, "left_knee", width, height)
            right_knee = point_from_kpts(kpts_xy, kpts_conf, "right_knee", width, height)
            if left_knee["confidence"] >= 0.2 and right_knee["confidence"] >= 0.2:
                center_x = (left_knee["x"] + right_knee["x"]) / 2
                center_y = (left_knee["y"] + right_knee["y"]) / 2
                row.update(
                    {
                        "knees_found": True,
                        "person_confidence": person_conf,
                        "left_knee_x": left_knee["x"],
                        "left_knee_y": left_knee["y"],
                        "left_knee_confidence": left_knee["confidence"],
                        "right_knee_x": right_knee["x"],
                        "right_knee_y": right_knee["y"],
                        "right_knee_confidence": right_knee["confidence"],
                        "knee_center_x": center_x,
                        "knee_center_y": center_y,
                    }
                )

        if row["diabolo_found"] and row["knees_found"]:
            row["diabolo_side"] = "right" if row["diabolo_x"] > row["knee_center_x"] else "left"

        rows.append(row)
        if args.preview_every and (frame_id == 1 or frame_id % args.preview_every == 0):
            draw_preview(image, row, preview_dir / f"frame_{frame_id:06d}.jpg")
    cap.release()

    csv_path = args.out / "knee_diabolo_points.csv"
    fieldnames = sorted({key for row in rows for key in row})
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    knee_rows = [row for row in rows if row.get("knees_found")]
    diabolo_rows = [row for row in rows if row.get("diabolo_found")]
    both_rows = [row for row in rows if row.get("knees_found") and row.get("diabolo_found")]
    knee_centers = [float(row["knee_center_x"]) for row in knee_rows]
    knee_conf = [
        min(float(row["left_knee_confidence"]), float(row["right_knee_confidence"]))
        for row in knee_rows
    ]
    side_changes = 0
    prev_side = None
    for row in both_rows:
        side = row.get("diabolo_side")
        if prev_side and side and side != prev_side:
            side_changes += 1
        if side:
            prev_side = side

    summary = {
        "video": str(args.video),
        "frames": frame_count,
        "diabolo_found": len(diabolo_rows),
        "diabolo_coverage": round(len(diabolo_rows) / frame_count, 3) if frame_count else 0,
        "knees_found": len(knee_rows),
        "knee_coverage": round(len(knee_rows) / frame_count, 3) if frame_count else 0,
        "both_found": len(both_rows),
        "both_coverage": round(len(both_rows) / frame_count, 3) if frame_count else 0,
        "knee_center_x_avg": round(sum(knee_centers) / len(knee_centers), 2) if knee_centers else None,
        "knee_center_x_std": round(stdev(knee_centers), 2),
        "knee_min_conf_avg": round(sum(knee_conf) / len(knee_conf), 3) if knee_conf else None,
        "diabolo_side_changes": side_changes,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"CSV: {csv_path}")
    print(f"Previews: {preview_dir}")


if __name__ == "__main__":
    main()
