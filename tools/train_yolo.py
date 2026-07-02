from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a simple YOLO diabolo detector.")
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "datasets" / "diabolo_combined_yolo" / "data.yaml",
        help="Path to YOLO data.yaml.",
    )
    parser.add_argument("--model", default=str(ROOT / "models" / "pretrained" / "yolo11n.pt"), help="YOLO pretrained model, e.g. yolo11n.pt or yolo11s.pt.")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", default="-1", help="Batch size. Use -1 for Ultralytics auto batch.")
    parser.add_argument("--project", default=str(ROOT / "runs" / "detect"))
    parser.add_argument("--name", default="diabolo_yolo11n")
    parser.add_argument("--device", default=None, help="Use 0 for GPU, cpu for CPU, or omit for auto.")
    return parser.parse_args()


def count_files(path: Path, pattern: str) -> int:
    return len(list(path.glob(pattern)))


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

    train_images = count_files(dataset_root / "images" / "train", "*.png")
    val_images = count_files(dataset_root / "images" / "val", "*.png")
    train_labels = count_files(dataset_root / "labels" / "train", "*.txt")
    val_labels = count_files(dataset_root / "labels" / "val", "*.txt")

    print("Dataset check")
    print(f"  root: {dataset_root}")
    print(f"  train images: {train_images}, train labels: {train_labels}")
    print(f"  val images:   {val_images}, val labels:   {val_labels}")

    if train_images == 0 or val_images == 0:
        raise SystemExit("Dataset has no train or val images.")
    if train_images != train_labels or val_images != val_labels:
        raise SystemExit("Image/label counts do not match.")
    if train_images < 500:
        print("  warning: this is a small dataset; use this run as a pipeline test.")


def main() -> None:
    args = parse_args()
    data_yaml = args.data.resolve()
    validate_dataset(data_yaml)

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Ultralytics is not installed.\n"
            "Install it in a Python 3.10-3.12 environment:\n"
            "  python -m pip install ultralytics\n"
            "Then rerun this script."
        ) from exc

    batch: int | float
    batch = int(args.batch) if str(args.batch).lstrip("-").isdigit() else float(args.batch)

    model = YOLO(args.model)
    train_kwargs = {
        "data": str(data_yaml),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": batch,
        "project": args.project,
        "name": args.name,
        "pretrained": True,
        "patience": 20,
        "cache": "disk",
        "plots": True,
    }
    if args.device:
        train_kwargs["device"] = args.device

    print("Starting YOLO training")
    print(f"  model: {args.model}")
    print(f"  data:  {data_yaml}")
    results = model.train(**train_kwargs)

    best = Path(args.project) / args.name / "weights" / "best.pt"
    print("\nTraining finished.")
    print(f"Best weights should be at: {best}")
    print("Run validation/inference with that weights file after training.")
    return results


if __name__ == "__main__":
    if sys.version_info >= (3, 13):
        print("Warning: PyTorch/Ultralytics may not support Python 3.13+ well. Python 3.10-3.12 is recommended.")
    main()
