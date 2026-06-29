from __future__ import annotations

import argparse
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Combine multiple YOLO datasets into one.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        type=Path,
        default=[
            ROOT / "datasets" / "track_foot_pass_try_yolo_clean_auto",
            ROOT / "datasets" / "foot2_yolo",
        ],
    )
    parser.add_argument("--out", type=Path, default=ROOT / "datasets" / "diabolo_combined_yolo")
    return parser.parse_args()


def ensure_empty(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_subset(dataset: Path, out: Path, subset: str) -> tuple[int, int]:
    image_dir = dataset / "images" / subset
    label_dir = dataset / "labels" / subset
    if not image_dir.exists() or not label_dir.exists():
        return 0, 0

    prefix = dataset.name
    image_count = 0
    label_count = 0
    for image_path in sorted(image_dir.glob("*.png")):
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            continue
        out_image = out / "images" / subset / f"{prefix}_{image_path.name}"
        out_label = out / "labels" / subset / f"{prefix}_{label_path.name}"
        shutil.copy2(image_path, out_image)
        shutil.copy2(label_path, out_label)
        image_count += 1
        label_count += 1
    return image_count, label_count


def main() -> None:
    args = parse_args()
    out = args.out.resolve()
    ensure_empty(out)
    for subset in ("train", "val"):
        (out / "images" / subset).mkdir(parents=True, exist_ok=True)
        (out / "labels" / subset).mkdir(parents=True, exist_ok=True)

    lines = ["# Combined YOLO Dataset", ""]
    total_images = 0
    total_labels = 0
    for dataset in args.datasets:
        dataset = dataset.resolve()
        if not dataset.exists():
            raise SystemExit(f"Missing dataset: {dataset}")
        lines.append(f"## {dataset.name}")
        for subset in ("train", "val"):
            images, labels = copy_subset(dataset, out, subset)
            total_images += images
            total_labels += labels
            lines.append(f"- {subset}: {images} images, {labels} labels")
        lines.append("")

    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: diabolo\n",
        encoding="utf-8",
    )
    lines.append(f"Total: {total_images} images, {total_labels} labels")
    lines.append("")
    lines.append("This combined dataset trains only diabolo detection. Counting requires a separate trajectory/state-machine layer.")
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Combined dataset: {out}")
    print(f"Images: {total_images}")
    print(f"Labels: {total_labels}")


if __name__ == "__main__":
    main()
