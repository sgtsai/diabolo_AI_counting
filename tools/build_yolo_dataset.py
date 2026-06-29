from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEPS = ROOT / ".deps"
if DEPS.exists():
    sys.path.insert(0, str(DEPS))

import cv2  # type: ignore
import numpy as np  # type: ignore


@dataclass
class DatasetReport:
    zip_path: str
    video_path: str
    output_dir: str
    class_names: list[str]
    video_width: int
    video_height: int
    video_fps: float
    video_frame_count: int
    label_count: int
    image_count: int
    train_count: int
    val_count: int
    first_frame: int
    last_frame: int
    missing_frames: list[int]
    missing_labels: list[str]
    bad_labels: list[str]
    bbox_min: dict[str, float]
    bbox_max: dict[str, float]
    notes: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a YOLO dataset from CVAT label zip and matching video.")
    parser.add_argument("--zip", required=True, type=Path, help="Labels-only Darknet/YOLO zip exported from CVAT.")
    parser.add_argument("--video", required=True, type=Path, help="Original video used for annotation.")
    parser.add_argument("--out", default=ROOT / "datasets" / "track_foot_pass_try_yolo", type=Path)
    parser.add_argument("--val-ratio", default=0.2, type=float)
    parser.add_argument("--image-ext", default=".png")
    parser.add_argument("--min-frame", default=None, type=int, help="Lowest frame number to include.")
    parser.add_argument("--max-frame", default=None, type=int, help="Highest frame number to include.")
    return parser.parse_args()


def safe_extract(zip_path: Path, dest: Path) -> None:
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise ValueError(f"Unsafe zip path: {member.filename}")
        zf.extractall(dest)


def read_class_names(extracted: Path) -> list[str]:
    names = extracted / "obj.names"
    if not names.exists():
        return ["diabolo"]
    return [line.strip() for line in names.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_labels(label_dir: Path) -> dict[int, Path]:
    labels: dict[int, Path] = {}
    for path in sorted(label_dir.glob("frame_*.txt")):
        try:
            frame_no = int(path.stem.replace("frame_", ""))
        except ValueError:
            continue
        labels[frame_no] = path
    return labels


def validate_label_file(path: Path, class_count: int) -> tuple[list[str], list[tuple[int, float, float, float, float]]]:
    errors: list[str] = []
    boxes: list[tuple[int, float, float, float, float]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"{path.name}:{line_no}: expected 5 YOLO values, got {len(parts)}")
            continue
        try:
            cls = int(parts[0])
            x, y, w, h = (float(v) for v in parts[1:])
        except ValueError:
            errors.append(f"{path.name}:{line_no}: non-numeric value")
            continue
        if cls < 0 or cls >= class_count:
            errors.append(f"{path.name}:{line_no}: class {cls} out of range")
        if any(v < 0 or v > 1 for v in (x, y, w, h)):
            errors.append(f"{path.name}:{line_no}: bbox outside 0..1")
        if w <= 0 or h <= 0:
            errors.append(f"{path.name}:{line_no}: non-positive bbox size")
        boxes.append((cls, x, y, w, h))
    return errors, boxes


def ensure_empty(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_label(src: Path, dst: Path) -> None:
    dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")


def write_image(path: Path, image, extension: str) -> bool:
    ok, encoded = cv2.imencode(extension, image)
    if not ok:
        return False
    path.write_bytes(encoded.tobytes())
    return True


def read_image(path: Path):
    data = path.read_bytes()
    array = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    return array


def draw_preview(image_path: Path, label_path: Path, out_path: Path, class_names: list[str]) -> None:
    image = read_image(image_path)
    if image is None:
        return
    height, width = image.shape[:2]
    _, boxes = validate_label_file(label_path, len(class_names))
    for cls, x, y, w, h in boxes:
        x1 = int((x - w / 2) * width)
        y1 = int((y - h / 2) * height)
        x2 = int((x + w / 2) * width)
        y2 = int((y + h / 2) * height)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
        label = class_names[cls] if cls < len(class_names) else str(cls)
        cv2.putText(image, label, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
    write_image(out_path, image, ".jpg")


def main() -> None:
    args = parse_args()
    zip_path = args.zip.resolve()
    video_path = args.video.resolve()
    out_dir = args.out.resolve()
    extracted = out_dir / "_extracted_labels"
    temp_images = out_dir / "_all_images"

    ensure_empty(out_dir)
    extracted.mkdir(parents=True)
    safe_extract(zip_path, extracted)

    class_names = read_class_names(extracted)
    label_dir = extracted / "obj_train_data"
    labels = read_labels(label_dir)
    if not labels:
        raise SystemExit("No frame_*.txt labels found in obj_train_data.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")

    video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_fps = float(cap.get(cv2.CAP_PROP_FPS))
    video_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    min_label_frame = min(labels)
    max_label_frame = max(labels)
    first_frame = max(min_label_frame, args.min_frame) if args.min_frame is not None else min_label_frame
    last_frame = min(max_label_frame, args.max_frame) if args.max_frame is not None else max_label_frame
    labels = {frame_no: path for frame_no, path in labels.items() if first_frame <= frame_no <= last_frame}
    if not labels:
        raise SystemExit(f"No labels remain after applying frame range {first_frame}..{last_frame}.")
    missing_frames: list[int] = []
    bad_labels: list[str] = []
    bbox_min = {"x": 1.0, "y": 1.0, "w": 1.0, "h": 1.0}
    bbox_max = {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0}

    temp_images.mkdir(parents=True)
    image_paths: dict[int, Path] = {}
    for frame_no in range(first_frame, last_frame + 1):
        if frame_no not in labels:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, frame = cap.read()
        if not ok:
            missing_frames.append(frame_no)
            continue
        image_path = temp_images / f"frame_{frame_no:06d}{args.image_ext}"
        if not write_image(image_path, frame, args.image_ext):
            missing_frames.append(frame_no)
            continue
        image_paths[frame_no] = image_path

        errors, boxes = validate_label_file(labels[frame_no], len(class_names))
        bad_labels.extend(errors)
        for _, x, y, w, h in boxes:
            bbox_min["x"] = min(bbox_min["x"], x)
            bbox_min["y"] = min(bbox_min["y"], y)
            bbox_min["w"] = min(bbox_min["w"], w)
            bbox_min["h"] = min(bbox_min["h"], h)
            bbox_max["x"] = max(bbox_max["x"], x)
            bbox_max["y"] = max(bbox_max["y"], y)
            bbox_max["w"] = max(bbox_max["w"], w)
            bbox_max["h"] = max(bbox_max["h"], h)

    frame_numbers = sorted(image_paths)
    val_count = max(1, int(round(len(frame_numbers) * args.val_ratio)))
    split_at = max(1, len(frame_numbers) - val_count)
    train_frames = frame_numbers[:split_at]
    val_frames = frame_numbers[split_at:]

    for subset, frames in (("train", train_frames), ("val", val_frames)):
        (out_dir / "images" / subset).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / subset).mkdir(parents=True, exist_ok=True)
        for frame_no in frames:
            image_dst = out_dir / "images" / subset / image_paths[frame_no].name
            label_dst = out_dir / "labels" / subset / labels[frame_no].name
            shutil.copy2(image_paths[frame_no], image_dst)
            copy_label(labels[frame_no], label_dst)

    (out_dir / "data.yaml").write_text(
        f"path: {out_dir.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"names:\n  0: {class_names[0] if class_names else 'diabolo'}\n",
        encoding="utf-8",
    )

    preview_dir = out_dir / "quality_samples"
    preview_dir.mkdir(exist_ok=True)
    sample_indexes = sorted(set([
        first_frame,
        first_frame + (last_frame - first_frame) // 4,
        first_frame + (last_frame - first_frame) // 2,
        first_frame + (last_frame - first_frame) * 3 // 4,
        last_frame,
    ]))
    for frame_no in sample_indexes:
        if frame_no not in image_paths:
            continue
        draw_preview(image_paths[frame_no], labels[frame_no], preview_dir / f"frame_{frame_no:06d}_preview.jpg", class_names)

    notes: list[str] = []
    if len(frame_numbers) < 1500:
        notes.append("Small dataset: useful for pipeline testing, but weak for robust training.")
    if video_frame_count and last_frame >= video_frame_count:
        notes.append("Some label frame numbers exceed the decoded video frame count.")
    if bbox_max["w"] - bbox_min["w"] < 0.02 and bbox_max["h"] - bbox_min["h"] < 0.02:
        notes.append("BBox size varies very little; visually inspect previews to ensure interpolation is not too rigid.")
    notes.append("Train/val split is chronological to reduce near-duplicate leakage from adjacent frames.")

    report = DatasetReport(
        zip_path=str(zip_path),
        video_path=str(video_path),
        output_dir=str(out_dir),
        class_names=class_names,
        video_width=video_width,
        video_height=video_height,
        video_fps=video_fps,
        video_frame_count=video_frame_count,
        label_count=len(labels),
        image_count=len(frame_numbers),
        train_count=len(train_frames),
        val_count=len(val_frames),
        first_frame=first_frame,
        last_frame=last_frame,
        missing_frames=missing_frames,
        missing_labels=[],
        bad_labels=bad_labels[:50],
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        notes=notes,
    )

    (out_dir / "quality_report.json").write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    (out_dir / "_extracted_labels").mkdir(exist_ok=True)
    shutil.rmtree(temp_images)

    print(json.dumps(asdict(report), indent=2))


if __name__ == "__main__":
    main()
