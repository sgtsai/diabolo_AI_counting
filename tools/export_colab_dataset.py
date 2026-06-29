from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a Colab-ready YOLO dataset zip.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "datasets" / "diabolo_combined_yolo",
        help="Local YOLO dataset folder with images/ and labels/.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "exports" / "colab" / "diabolo_dataset",
        help="Temporary export dataset folder.",
    )
    parser.add_argument(
        "--zip",
        type=Path,
        default=ROOT / "exports" / "colab" / "diabolo_dataset_colab.zip",
        help="Output zip path.",
    )
    return parser.parse_args()


def remove_or_timestamp(path: Path) -> Path:
    if not path.exists():
        return path

    def retry_remove(func, failed_path, exc_info):
        os.chmod(failed_path, 0o700)
        func(failed_path)

    try:
        shutil.rmtree(path, onexc=retry_remove)
        return path
    except PermissionError:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        fallback = path.with_name(f"{path.name}_{timestamp}")
        print(f"Warning: old export folder is locked: {path}")
        print(f"Using new export folder: {fallback}")
        return fallback


def main() -> None:
    args = parse_args()
    dataset = args.dataset.resolve()
    out_dir = args.out_dir.resolve()
    zip_path = args.zip.resolve()

    if not (dataset / "images").exists() or not (dataset / "labels").exists():
        raise SystemExit(f"Dataset missing images/ or labels/: {dataset}")

    out_dir = remove_or_timestamp(out_dir)
    if out_dir.name != "diabolo_dataset":
        zip_path = zip_path.with_name(f"{out_dir.name}_colab.zip")
    out_dir.mkdir(parents=True, exist_ok=True)

    shutil.copytree(dataset / "images", out_dir / "images")
    shutil.copytree(dataset / "labels", out_dir / "labels")
    (out_dir / "data.yaml").write_text(
        "path: /content/diabolo_dataset\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: diabolo\n",
        encoding="utf-8",
    )

    if zip_path.exists():
        zip_path.unlink()
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    archive_base = zip_path.with_suffix("")
    shutil.make_archive(str(archive_base), "zip", root_dir=out_dir.parent, base_dir=out_dir.name)

    print(f"Export folder: {out_dir}")
    print(f"Zip: {zip_path}")


if __name__ == "__main__":
    main()
