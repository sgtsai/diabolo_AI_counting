from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run diabolo YOLO prediction.")
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / "diabolo_best.pt")
    parser.add_argument("--source", type=str, default=str(ROOT / "datasets" / "track_foot_pass_try_yolo_clean_auto" / "images" / "val"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None, help="Use 0 for GPU, cpu for CPU, or omit for auto.")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold. Lower values suppress overlapping boxes more.")
    parser.add_argument("--max-det", type=int, default=1, help="Maximum detections per image/frame. Use 1 for this single-diabolo task.")
    parser.add_argument("--keep-old", action="store_true", help="Do not delete the previous prediction output folder.")
    parser.add_argument("--save-txt", action="store_true", help="Save YOLO txt prediction files.")
    parser.add_argument("--save-conf", action="store_true", help="Include confidence in saved txt files.")
    return parser.parse_args()


def remove_output_dir(path: Path) -> Path:
    if not path.exists():
        return path

    def retry_remove(func, failed_path, exc_info):
        try:
            os.chmod(failed_path, 0o700)
            func(failed_path)
        except Exception:
            raise

    try:
        shutil.rmtree(path, onexc=retry_remove)
        return path
    except PermissionError:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        fallback = path.with_name(f"{path.name}_{timestamp}")
        print(f"Warning: could not delete locked output folder: {path}")
        print(f"Writing current prediction to: {fallback}")
        return fallback


def main() -> None:
    args = parse_args()
    if not args.weights.exists():
        raise SystemExit(f"Missing weights: {args.weights}")

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Ultralytics is not installed. Run: python -m pip install -r requirements-yolo.txt") from exc

    model = YOLO(str(args.weights))
    output_dir = ROOT / "runs" / "predict" / "diabolo"
    if output_dir.exists() and not args.keep_old:
        output_dir = remove_output_dir(output_dir)

    kwargs = {
        "source": args.source,
        "conf": args.conf,
        "imgsz": args.imgsz,
        "iou": args.iou,
        "max_det": args.max_det,
        "save": True,
        "save_txt": args.save_txt,
        "save_conf": args.save_conf,
        "project": str(output_dir.parent),
        "name": output_dir.name,
        "exist_ok": True,
    }
    if args.device:
        kwargs["device"] = args.device

    results = model.predict(**kwargs)
    print("\nPrediction summary")
    print(f"  weights: {args.weights}")
    print(f"  source:  {args.source}")
    print(f"  output:  {output_dir}")
    print("\nPer image/video frame, each detection contains:")
    print("  class id/name, confidence, xyxy pixels, xywh pixels, normalized xywh")
    return results


if __name__ == "__main__":
    main()
