from __future__ import annotations

import argparse
import random
import shutil
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import cv2


KEYPOINTS = [
    "diabolo",
    "right_stick",
    "left_stick",
    "left_side_leg",
    "right_side_leg",
]


@dataclass
class Point:
    x: float
    y: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert CVAT point labels to a YOLO pose dataset.")
    parser.add_argument("--zip", default="label_exports/point_version_cvat.zip", help="CVAT XML zip.")
    parser.add_argument("--video", default="reference_videos/train_video_15s.mp4", help="Video used for the labeled frames.")
    parser.add_argument("--output", default="datasets/diabolo_points_pose", help="Output YOLO pose dataset directory.")
    parser.add_argument("--left-switch-frame", type=int, default=341, help="Frame where the valid left_stick changes to the moving point.")
    parser.add_argument("--frame-start", type=int, default=None, help="First CVAT image id/frame to include.")
    parser.add_argument("--frame-end", type=int, default=None, help="Last CVAT image id/frame to include.")
    parser.add_argument("--prefix", default="", help="Prefix for exported image/label filenames.")
    parser.add_argument("--append", action="store_true", help="Append to an existing dataset instead of clearing output.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--padding", type=float, default=0.06, help="BBox padding as a fraction of max image side.")
    return parser.parse_args()


def read_cvat_xml(zip_path: Path) -> ET.Element:
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open("annotations.xml") as file:
            return ET.fromstring(file.read())


def parse_point(raw: str) -> Point:
    x, y = raw.split(",", 1)
    return Point(float(x), float(y))


def load_points(root: ET.Element, left_switch_frame: int, frame_start: int | None, frame_end: int | None) -> tuple[dict[int, dict[str, Point]], int, int]:
    original = root.find("./meta/original_size")
    if original is None:
        raise ValueError("Missing original_size in CVAT XML.")
    width = int(original.findtext("width", "0"))
    height = int(original.findtext("height", "0"))
    if not width or not height:
        raise ValueError("Invalid original image size in CVAT XML.")

    frames: dict[int, dict[str, Point]] = {}
    left_stick_before_switch: Point | None = None

    for image in root.findall("image"):
        frame = int(image.attrib["id"])
        if frame_start is not None and frame < frame_start:
            continue
        if frame_end is not None and frame > frame_end:
            continue
        label_points: dict[str, list[Point]] = {name: [] for name in KEYPOINTS}
        for point_node in image.findall("points"):
            label = point_node.attrib.get("label", "")
            if label not in label_points:
                continue
            label_points[label].append(parse_point(point_node.attrib["points"]))

        if frame == left_switch_frame - 1 and label_points["left_stick"]:
            left_stick_before_switch = label_points["left_stick"][0]

        selected: dict[str, Point] = {}
        for label in KEYPOINTS:
            candidates = label_points[label]
            if not candidates:
                continue
            if label == "left_stick" and frame >= left_switch_frame and len(candidates) > 1:
                selected[label] = select_new_left_stick(candidates, left_stick_before_switch)
            else:
                selected[label] = candidates[0]

        if all(label in selected for label in KEYPOINTS):
            frames[frame] = selected

    return frames, width, height


def select_new_left_stick(candidates: list[Point], stale_point: Point | None) -> Point:
    if stale_point is None:
        return candidates[0]
    return max(candidates, key=lambda point: distance(point, stale_point))


def distance(a: Point, b: Point) -> float:
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5


def prepare_output(output: Path, append: bool) -> None:
    if output.exists() and not append:
        shutil.rmtree(output)
    for split in ("train", "val"):
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)


def write_data_yaml(output: Path) -> None:
    names = "\n".join(f"  {idx}: {name}" for idx, name in enumerate(["diabolo_foot_scene"]))
    keypoint_names = "\n".join(f"  - {name}" for name in KEYPOINTS)
    content = f"""path: .
train: images/train
val: images/val

names:
{names}

kpt_shape: [5, 3]
keypoint_names:
{keypoint_names}
"""
    (output / "data.yaml").write_text(content, encoding="utf-8")


def yolo_pose_line(points: dict[str, Point], width: int, height: int, padding_ratio: float) -> str:
    padding = padding_ratio * max(width, height)
    xs = [points[label].x for label in KEYPOINTS]
    ys = [points[label].y for label in KEYPOINTS]
    x1 = max(0.0, min(xs) - padding)
    y1 = max(0.0, min(ys) - padding)
    x2 = min(float(width), max(xs) + padding)
    y2 = min(float(height), max(ys) + padding)
    cx = ((x1 + x2) / 2) / width
    cy = ((y1 + y2) / 2) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height

    values = [0, cx, cy, bw, bh]
    for label in KEYPOINTS:
        point = points[label]
        values.extend([point.x / width, point.y / height, 2])
    return " ".join(str(value) if isinstance(value, int) else f"{value:.6f}" for value in values)


def split_frames(frames: list[int], val_ratio: float, seed: int) -> tuple[set[int], set[int]]:
    rng = random.Random(seed)
    shuffled = frames[:]
    rng.shuffle(shuffled)
    val_count = max(1, round(len(shuffled) * val_ratio))
    val = set(shuffled[:val_count])
    train = set(shuffled[val_count:])
    return train, val


def export_dataset(video_path: Path, output: Path, frames: dict[int, dict[str, Point]], width: int, height: int, args: argparse.Namespace) -> None:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    train_frames, val_frames = split_frames(sorted(frames), args.val_ratio, args.seed)
    written = 0
    for frame_id in sorted(frames):
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id - 1)
        ok, image = capture.read()
        if not ok:
            continue
        split = "val" if frame_id in val_frames else "train"
        stem = f"{args.prefix}frame_{frame_id:06d}"
        image_path = output / "images" / split / f"{stem}.jpg"
        label_path = output / "labels" / split / f"{stem}.txt"
        cv2.imwrite(str(image_path), image)
        label_path.write_text(yolo_pose_line(frames[frame_id], width, height, args.padding) + "\n", encoding="utf-8")
        written += 1

    capture.release()
    write_data_yaml(output)
    print(f"Exported {written} frames to {output}")
    print(f"Train: {len(train_frames)}  Val: {len(val_frames)}")
    print(f"Data YAML: {output / 'data.yaml'}")


def main() -> None:
    args = parse_args()
    zip_path = Path(args.zip)
    video_path = Path(args.video)
    output = Path(args.output)

    root = read_cvat_xml(zip_path)
    frames, width, height = load_points(root, args.left_switch_frame, args.frame_start, args.frame_end)
    prepare_output(output, args.append)
    export_dataset(video_path, output, frames, width, height, args)


if __name__ == "__main__":
    main()
