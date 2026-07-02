from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLO pose model for diabolo stick/leg keypoints.")
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "datasets" / "diabolo_points_pose_v2" / "data.yaml",
        help="Path to YOLO pose data.yaml.",
    )
    parser.add_argument("--model", default=str(ROOT / "models" / "pretrained" / "yolo11n-pose.pt"), help="Pose model, e.g. yolo11n-pose.pt or yolo11s-pose.pt.")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", default="-1", help="Batch size. Use -1 for Ultralytics auto batch.")
    parser.add_argument("--project", default=str(ROOT / "runs" / "pose"))
    parser.add_argument("--name", default="diabolo_points_yolo11n_pose")
    parser.add_argument("--device", default=None, help="Use 0 for GPU, cpu for CPU, or omit for auto.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--validate-only", action="store_true", help="Only check dataset format, then exit.")
    return parser.parse_args()


def count_images(path: Path) -> int:
    return sum(len(list(path.glob(pattern))) for pattern in ("*.jpg", "*.jpeg", "*.png"))


def validate_dataset(data_yaml: Path) -> None:
    if not data_yaml.exists():
        raise SystemExit(f"Missing data.yaml: {data_yaml}")

    dataset_root = data_yaml.parent
    required = [
        dataset_root / "images" / "train",
        dataset_root / "images" / "val",
        dataset_root / "labels" / "train",
        dataset_root / "labels" / "val",
    ]
    for path in required:
        if not path.exists():
            raise SystemExit(f"Missing dataset folder: {path}")

    train_images = count_images(dataset_root / "images" / "train")
    val_images = count_images(dataset_root / "images" / "val")
    train_labels = len(list((dataset_root / "labels" / "train").glob("*.txt")))
    val_labels = len(list((dataset_root / "labels" / "val").glob("*.txt")))

    print("Pose dataset check")
    print(f"  root: {dataset_root}")
    print(f"  train images: {train_images}, train labels: {train_labels}")
    print(f"  val images:   {val_images}, val labels:   {val_labels}")

    if train_images == 0 or val_images == 0:
        raise SystemExit("Dataset has no train or val images.")
    if train_images != train_labels or val_images != val_labels:
        raise SystemExit("Image/label counts do not match.")
    if train_images < 1000:
        print("  warning: this is a small pose dataset; use this run as a pipeline test.")

    sample_label = next((dataset_root / "labels" / "train").glob("*.txt"), None)
    if sample_label:
        values = sample_label.read_text(encoding="utf-8").split()
        if len(values) != 20:
            raise SystemExit(f"Unexpected pose label length in {sample_label}: got {len(values)}, expected 20.")


def parse_batch(value: str) -> int | float:
    return int(value) if value.lstrip("-").isdigit() else float(value)


def main() -> None:
    args = parse_args()
    data_yaml = args.data.resolve()
    validate_dataset(data_yaml)
    if args.validate_only:
        print("Dataset validation passed.")
        return None

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Ultralytics is not installed.\n"
            "Install it with:\n"
            "  python -m pip install ultralytics"
        ) from exc

    model = YOLO(args.model)
    train_kwargs = {
        "data": str(data_yaml),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": parse_batch(str(args.batch)),
        "project": args.project,
        "name": args.name,
        "pretrained": True,
        "patience": 30,
        "cache": "disk",
        "plots": True,
        "workers": args.workers,
    }
    if args.device:
        train_kwargs["device"] = args.device

    print("Starting YOLO pose training")
    print(f"  model: {args.model}")
    print(f"  data:  {data_yaml}")
    results = model.train(**train_kwargs)

    best = Path(args.project) / args.name / "weights" / "best.pt"
    print("\nPose training finished.")
    print(f"Best weights should be at: {best}")
    return results


if __name__ == "__main__":
    if sys.version_info >= (3, 13):
        print("Warning: PyTorch/Ultralytics may not support Python 3.13+ well. Python 3.10-3.12 is recommended.")
    main()
