from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEPS = ROOT / ".deps"
if DEPS.exists():
    sys.path.insert(0, str(DEPS))

import cv2  # type: ignore
import numpy as np  # type: ignore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create color-assisted draft diabolo labels from an existing YOLO dataset.")
    parser.add_argument("--dataset", type=Path, required=True, help="YOLO dataset folder.")
    parser.add_argument("--out", type=Path, default=None, help="Output folder. Defaults to <dataset>_color_draft.")
    parser.add_argument("--hue-window", type=int, default=12)
    parser.add_argument("--sat-min", type=int, default=55)
    parser.add_argument("--val-min", type=int, default=35)
    parser.add_argument("--min-area", type=int, default=40)
    parser.add_argument("--max-area", type=int, default=9000)
    parser.add_argument("--motion-threshold", type=int, default=18)
    parser.add_argument("--motion-weight", type=float, default=2.0)
    parser.add_argument("--preview-limit", type=int, default=40)
    return parser.parse_args()


def read_image(path: Path):
    return cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)


def write_image(path: Path, image) -> None:
    ok, encoded = cv2.imencode(".jpg", image)
    if ok:
        path.write_bytes(encoded.tobytes())


def iter_pairs(dataset: Path):
    for subset in ("train", "val"):
        image_dir = dataset / "images" / subset
        label_dir = dataset / "labels" / subset
        for image_path in sorted(image_dir.glob("frame_*.png")):
            label_path = label_dir / f"{image_path.stem}.txt"
            if label_path.exists():
                yield subset, image_path, label_path


def read_yolo_box(label_path: Path, width: int, height: int):
    lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return None
    parts = lines[0].split()
    if len(parts) < 5:
        return None
    _, x, y, w, h = parts[:5]
    x = float(x) * width
    y = float(y) * height
    w = float(w) * width
    h = float(h) * height
    x1 = max(0, int(x - w / 2))
    y1 = max(0, int(y - h / 2))
    x2 = min(width - 1, int(x + w / 2))
    y2 = min(height - 1, int(y + h / 2))
    return x, y, w, h, x1, y1, x2, y2


def circular_hue_distance(values, center):
    diff = np.abs(values.astype(np.int16) - int(center))
    return np.minimum(diff, 180 - diff)


def learn_hue(dataset: Path) -> int:
    hue_values = []
    for _, image_path, label_path in iter_pairs(dataset):
        image = read_image(image_path)
        if image is None:
            continue
        height, width = image.shape[:2]
        box = read_yolo_box(label_path, width, height)
        if box is None:
            continue
        _, _, _, _, x1, y1, x2, y2 = box
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        mask = (sat > 45) & (val > 35)
        hue_values.extend(hsv[:, :, 0][mask].tolist())

    if not hue_values:
        raise SystemExit("Could not learn color from labeled boxes.")
    hist = np.bincount(np.array(hue_values, dtype=np.uint8), minlength=180)
    return int(np.argmax(hist))


def find_color_box(image, hue: int, args: argparse.Namespace, previous_center=None, previous_gray=None, human_center=None):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hue_dist = circular_hue_distance(hsv[:, :, 0], hue)
    color_mask_bool = (hue_dist <= args.hue_window) & (hsv[:, :, 1] >= args.sat_min) & (hsv[:, :, 2] >= args.val_min)
    if previous_gray is not None:
        motion_mask_bool = cv2.absdiff(gray, previous_gray) >= args.motion_threshold
        mask_bool = color_mask_bool & motion_mask_bool
    else:
        motion_mask_bool = None
        mask_bool = color_mask_bool
    mask = mask_bool.astype(np.uint8) * 255
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < args.min_area or area > args.max_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        aspect = max(w, h) / max(1, min(w, h))
        if aspect > 3.5:
            continue
        cx = x + w / 2
        cy = y + h / 2
        continuity = 1.0
        if previous_center is not None:
            continuity = max(0.05, 1.0 - np.hypot(cx - previous_center[0], cy - previous_center[1]) / 220)
        elif human_center is not None:
            continuity = max(0.05, 1.0 - np.hypot(cx - human_center[0], cy - human_center[1]) / 220)

        motion_score = 1.0
        if motion_mask_bool is not None:
            roi = motion_mask_bool[y : y + h, x : x + w]
            motion_ratio = float(roi.mean()) if roi.size else 0.0
            motion_score = 0.25 + args.motion_weight * motion_ratio
        score = float(area) * continuity * motion_score / max(1.0, aspect)
        candidates.append((score, x, y, w, h, cx, cy, area))

    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0]), gray


def write_yolo_label(path: Path, box, width: int, height: int) -> None:
    _, x, y, w, h, _, _, _ = box
    cx = (x + w / 2) / width
    cy = (y + h / 2) / height
    nw = w / width
    nh = h / height
    path.write_text(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n", encoding="utf-8")


def draw_preview(image, human_box, draft_box, out_path: Path) -> None:
    canvas = image.copy()
    if human_box is not None:
        _, _, _, _, x1, y1, x2, y2 = human_box
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(canvas, "human", (x1, max(18, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    if draft_box is not None:
        _, x, y, w, h, _, _, _ = draft_box
        x1 = int(x)
        y1 = int(y)
        x2 = int(x + w)
        y2 = int(y + h)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(canvas, "color", (x1, min(canvas.shape[0] - 8, y2 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    write_image(out_path, canvas)


def main() -> None:
    args = parse_args()
    dataset = args.dataset.resolve()
    out = args.out.resolve() if args.out else dataset.with_name(f"{dataset.name}_color_draft")
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    (out / "labels_color_draft").mkdir(parents=True)
    preview_dir = out / "previews"
    preview_dir.mkdir(parents=True)

    hue = learn_hue(dataset)
    rows = []
    previous_center = None
    previous_gray = None
    preview_count = 0
    for subset, image_path, label_path in iter_pairs(dataset):
        image = read_image(image_path)
        if image is None:
            continue
        height, width = image.shape[:2]
        human_box = read_yolo_box(label_path, width, height)
        human_center = None if human_box is None else (human_box[0], human_box[1])
        found = find_color_box(image, hue, args, previous_center, previous_gray, human_center)
        draft_box = None if found is None else found[0]
        previous_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if found is None else found[1]
        status = "found" if draft_box is not None else "missing"
        distance = ""
        if draft_box is not None:
            _, _, _, _, cx, cy, _area = draft_box[0], draft_box[1], draft_box[2], draft_box[3], draft_box[5], draft_box[6], draft_box[7]
            previous_center = (cx, cy)
            label_out = out / "labels_color_draft" / f"{image_path.stem}.txt"
            write_yolo_label(label_out, draft_box, width, height)
            if human_box is not None:
                hx, hy = human_box[0], human_box[1]
                distance = f"{np.hypot(cx - hx, cy - hy):.2f}"
        rows.append({"subset": subset, "image": image_path.name, "status": status, "distance_to_human": distance})
        shutil.copy2(image_path, out / "images" / image_path.name)
        if preview_count < args.preview_limit and (status == "missing" or distance == "" or (distance and float(distance) > 45)):
            draw_preview(image, human_box, draft_box, preview_dir / f"{image_path.stem}_preview.jpg")
            preview_count += 1

    with (out / "color_assist_report.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["subset", "image", "status", "distance_to_human"])
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "dataset": str(dataset),
        "output": str(out),
        "learned_hue": hue,
        "total": len(rows),
        "found": sum(1 for row in rows if row["status"] == "found"),
        "missing": sum(1 for row in rows if row["status"] == "missing"),
        "note": "Yellow preview boxes are color-assisted draft labels. Red boxes are existing human labels.",
    }
    (out / "color_assist_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
