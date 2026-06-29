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
    parser = argparse.ArgumentParser(description="Heuristically check diabolo bbox alignment.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--max-distance", type=float, default=95.0)
    parser.add_argument("--out-name", default="clean_auto")
    return parser.parse_args()


def read_image(path: Path):
    return cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)


def write_image(path: Path, image) -> None:
    ok, encoded = cv2.imencode(".jpg", image)
    if ok:
        path.write_bytes(encoded.tobytes())


def read_box(label_path: Path, width: int, height: int):
    line = label_path.read_text(encoding="utf-8").strip().splitlines()[0]
    cls, x, y, w, h = line.split()
    x = float(x) * width
    y = float(y) * height
    w = float(w) * width
    h = float(h) * height
    return int(cls), x, y, w, h


def detect_cyan_center(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # Broad cyan/blue range for the training video diabolo.
    mask = cv2.inRange(hsv, np.array([78, 35, 60]), np.array([112, 255, 255]))
    mask = cv2.medianBlur(mask, 5)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 80:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w > 180 or h > 180:
            continue
        aspect = max(w, h) / max(1, min(w, h))
        if aspect > 3.5:
            continue
        candidates.append((area, x, y, w, h))
    if not candidates:
        return None
    area, x, y, w, h = max(candidates, key=lambda item: item[0])
    return x + w / 2, y + h / 2, area, (x, y, w, h)


def iter_pairs(dataset: Path):
    for subset in ("train", "val"):
        image_dir = dataset / "images" / subset
        label_dir = dataset / "labels" / subset
        for image_path in sorted(image_dir.glob("frame_*.png")):
            label_path = label_dir / f"{image_path.stem}.txt"
            if label_path.exists():
                yield subset, image_path, label_path


def main() -> None:
    args = parse_args()
    dataset = args.dataset.resolve()
    rows = []
    good = []
    bad = []

    for subset, image_path, label_path in iter_pairs(dataset):
        image = read_image(image_path)
        if image is None:
            continue
        height, width = image.shape[:2]
        cls, bx, by, bw, bh = read_box(label_path, width, height)
        detected = detect_cyan_center(image)
        if detected is None:
            status = "unknown"
            distance = None
            cx = cy = None
        else:
            cx, cy, area, _ = detected
            distance = float(np.hypot(cx - bx, cy - by))
            status = "good" if distance <= args.max_distance else "bad"
        row = {
            "subset": subset,
            "frame": image_path.stem,
            "bbox_x": round(bx, 2),
            "bbox_y": round(by, 2),
            "detected_x": None if detected is None else round(cx, 2),
            "detected_y": None if detected is None else round(cy, 2),
            "distance": None if distance is None else round(distance, 2),
            "status": status,
        }
        rows.append(row)
        if status in ("good", "unknown"):
            good.append((subset, image_path, label_path))
        else:
            bad.append((subset, image_path, label_path, row))

    report_dir = dataset / "quality_samples" / "auto_check_bad"
    if report_dir.exists():
        shutil.rmtree(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    for _, image_path, label_path, row in bad[:20]:
        image = read_image(image_path)
        if image is None:
            continue
        height, width = image.shape[:2]
        _, bx, by, bw, bh = read_box(label_path, width, height)
        x1 = int(bx - bw / 2)
        y1 = int(by - bh / 2)
        x2 = int(bx + bw / 2)
        y2 = int(by + bh / 2)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
        if row["detected_x"] is not None:
            cv2.circle(image, (int(row["detected_x"]), int(row["detected_y"])), 9, (0, 255, 255), -1)
        cv2.putText(image, f"dist={row['distance']}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        write_image(report_dir / f"{image_path.stem}_badcheck.jpg", image)

    csv_path = dataset / "label_alignment_check.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    clean_dir = dataset.parent / f"{dataset.name}_{args.out_name}"
    if clean_dir.exists():
        shutil.rmtree(clean_dir)
    for subset in ("train", "val"):
        (clean_dir / "images" / subset).mkdir(parents=True, exist_ok=True)
        (clean_dir / "labels" / subset).mkdir(parents=True, exist_ok=True)
    for subset, image_path, label_path in good:
        shutil.copy2(image_path, clean_dir / "images" / subset / image_path.name)
        shutil.copy2(label_path, clean_dir / "labels" / subset / label_path.name)
    (clean_dir / "data.yaml").write_text(
        f"path: {clean_dir.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: diabolo\n",
        encoding="utf-8",
    )

    summary = {
        "total": len(rows),
        "kept_good_or_unknown": len(good),
        "flagged_bad": len(bad),
        "max_distance": args.max_distance,
        "csv": str(csv_path),
        "bad_preview_dir": str(report_dir),
        "clean_dataset": str(clean_dir),
        "note": "This is a heuristic cyan-object check. Review flagged previews before deleting labels permanently.",
    }
    (dataset / "label_alignment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
