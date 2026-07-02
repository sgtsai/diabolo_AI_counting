from __future__ import annotations

import argparse
import csv
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Color/motion assisted point auto-labeling for diabolo videos.")
    parser.add_argument("--video", type=Path, default=Path("reference_videos/test_auto_label.mp4"))
    parser.add_argument("--out", type=Path, default=Path("runs/auto_label_test/diabolo_auto"))
    parser.add_argument("--frame-start", type=int, default=1)
    parser.add_argument("--frame-end", type=int, default=None)
    parser.add_argument("--hue", type=int, default=92, help="OpenCV HSV hue center, 0-179. Cyan diabolo is often 85-100.")
    parser.add_argument("--hue-window", type=int, default=14)
    parser.add_argument("--sat-min", type=int, default=65)
    parser.add_argument("--val-min", type=int, default=45)
    parser.add_argument("--min-area", type=int, default=80)
    parser.add_argument("--max-area", type=int, default=6500)
    parser.add_argument("--motion-threshold", type=int, default=10)
    parser.add_argument("--preview-every", type=int, default=10)
    parser.add_argument("--keep-frames", action="store_true", help="Save extracted frames as jpg.")
    return parser.parse_args()


def circular_hue_distance(values, center: int):
    diff = np.abs(values.astype(np.int16) - int(center))
    return np.minimum(diff, 180 - diff)


def find_diabolo(image, args: argparse.Namespace, previous_gray=None, previous_center=None):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hue_dist = circular_hue_distance(hsv[:, :, 0], args.hue)
    color_mask = (hue_dist <= args.hue_window) & (hsv[:, :, 1] >= args.sat_min) & (hsv[:, :, 2] >= args.val_min)
    if previous_gray is not None:
        motion_mask = cv2.absdiff(gray, previous_gray) >= args.motion_threshold
        mask_bool = color_mask & motion_mask
    else:
        motion_mask = None
        mask_bool = color_mask

    mask = (mask_bool.astype(np.uint8) * 255)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    height, width = image.shape[:2]
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < args.min_area or area > args.max_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        aspect = max(w, h) / max(1, min(w, h))
        if aspect > 2.8:
            continue
        cx = x + w / 2
        cy = y + h / 2
        lower_body_bias = 0.4 + 0.9 * (cy / height)
        continuity = 1.0
        if previous_center is not None:
            jump = math.hypot(cx - previous_center[0], cy - previous_center[1])
            continuity = max(0.05, 1.0 - jump / max(width, height))
        motion_score = 1.0
        if motion_mask is not None:
            roi = motion_mask[y : y + h, x : x + w]
            motion_score = 0.25 + 2.5 * float(roi.mean() if roi.size else 0)
        score = area * lower_body_bias * continuity * motion_score / aspect
        candidates.append((score, x, y, w, h, cx, cy, area))

    if not candidates:
        return None, gray, mask
    return max(candidates, key=lambda item: item[0]), gray, mask


def draw_preview(image, frame_id: int, found, out_path: Path):
    canvas = image.copy()
    if found is not None:
        _, x, y, w, h, cx, cy, _ = found
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.circle(canvas, (int(cx), int(cy)), 5, (0, 0, 255), -1)
        cv2.putText(canvas, f"diabolo {frame_id}", (x, max(18, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    else:
        cv2.putText(canvas, f"missing {frame_id}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imwrite(str(out_path), canvas)


def write_cvat_xml(path: Path, video_name: str, width: int, height: int, frame_count: int, points: dict[int, tuple[float, float]]):
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "name").text = f"auto diabolo labels for {video_name}"
    ET.SubElement(task, "size").text = str(frame_count)
    labels = ET.SubElement(task, "labels")
    label = ET.SubElement(labels, "label")
    ET.SubElement(label, "name").text = "diabolo"
    ET.SubElement(label, "color").text = "#00bcd4"
    original = ET.SubElement(meta, "original_size")
    ET.SubElement(original, "width").text = str(width)
    ET.SubElement(original, "height").text = str(height)
    for frame_id in range(1, frame_count + 1):
        image = ET.SubElement(root, "image", id=str(frame_id), name=f"frame_{frame_id:06d}", width=str(width), height=str(height))
        if frame_id in points:
            x, y = points[frame_id]
            ET.SubElement(image, "points", label="diabolo", source="auto", occluded="0", points=f"{x:.2f},{y:.2f}", z_order="0")
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)


def main() -> None:
    args = parse_args()
    if not args.video.exists():
        raise SystemExit(f"Missing video: {args.video}")
    if args.out.exists():
        shutil.rmtree(args.out)
    preview_dir = args.out / "previews"
    frame_dir = args.out / "frames"
    preview_dir.mkdir(parents=True, exist_ok=True)
    if args.keep_frames:
        frame_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_end = args.frame_end or frame_count

    rows = []
    points = {}
    previous_gray = None
    previous_center = None
    for frame_id in range(1, frame_count + 1):
        ok, image = cap.read()
        if not ok:
            break
        if frame_id < args.frame_start or frame_id > frame_end:
            previous_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            continue
        found, gray, _mask = find_diabolo(image, args, previous_gray, previous_center)
        previous_gray = gray
        status = "missing"
        if found is not None:
            _, x, y, w, h, cx, cy, area = found
            previous_center = (cx, cy)
            points[frame_id] = (cx, cy)
            status = "found"
            rows.append({"frame": frame_id, "status": status, "x": f"{cx:.2f}", "y": f"{cy:.2f}", "area": f"{area:.1f}", "box": f"{x},{y},{w},{h}"})
        else:
            rows.append({"frame": frame_id, "status": status, "x": "", "y": "", "area": "", "box": ""})
        if args.preview_every and (frame_id == args.frame_start or frame_id % args.preview_every == 0 or found is None):
            draw_preview(image, frame_id, found, preview_dir / f"frame_{frame_id:06d}.jpg")
        if args.keep_frames:
            cv2.imwrite(str(frame_dir / f"frame_{frame_id:06d}.jpg"), image)

    cap.release()
    with (args.out / "diabolo_auto_points.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["frame", "status", "x", "y", "area", "box"])
        writer.writeheader()
        writer.writerows(rows)
    write_cvat_xml(args.out / "diabolo_auto_cvat.xml", args.video.name, width, height, frame_count, points)
    print(f"Video: {args.video}")
    print(f"Frames searched: {args.frame_start}-{frame_end}")
    print(f"Found: {len(points)} / {max(0, frame_end - args.frame_start + 1)}")
    print(f"Output: {args.out}")
    print(f"Preview: {preview_dir}")


if __name__ == "__main__":
    main()
