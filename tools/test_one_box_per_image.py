from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test whether YOLO returns exactly one diabolo box per image.")
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / "diabolo_best.pt")
    parser.add_argument(
        "--source",
        type=Path,
        default=ROOT / "datasets" / "track_foot_pass_try_yolo_clean_auto" / "images" / "val",
        help="Image folder to test.",
    )
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-det", type=int, default=10, help="Use >1 to reveal duplicate detections.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--csv", type=Path, default=ROOT / "runs" / "predict" / "one_box_report.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.weights.exists():
        raise SystemExit(f"Missing weights: {args.weights}")
    if not args.source.exists():
        raise SystemExit(f"Missing source: {args.source}")

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Ultralytics is not installed. Run: python -m pip install -r requirements-yolo.txt") from exc

    model = YOLO(str(args.weights))
    kwargs = {
        "source": str(args.source),
        "conf": args.conf,
        "iou": args.iou,
        "imgsz": args.imgsz,
        "max_det": args.max_det,
        "save": False,
        "verbose": False,
        "stream": True,
    }
    if args.device:
        kwargs["device"] = args.device

    rows = []
    zero = one = many = 0
    for result in model.predict(**kwargs):
        box_count = 0 if result.boxes is None else len(result.boxes)
        status = "ok" if box_count == 1 else "zero" if box_count == 0 else "many"
        zero += int(status == "zero")
        one += int(status == "ok")
        many += int(status == "many")

        best_conf = None
        if result.boxes is not None and box_count:
            best_conf = float(result.boxes.conf.max().item())

        rows.append(
            {
                "image": Path(result.path).name,
                "box_count": box_count,
                "status": status,
                "best_conf": "" if best_conf is None else f"{best_conf:.6f}",
            }
        )

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "box_count", "status", "best_conf"])
        writer.writeheader()
        writer.writerows(rows)

    total = len(rows)
    print("One-box test summary")
    print(f"  source: {args.source}")
    print(f"  total images: {total}")
    print(f"  exactly one box: {one}")
    print(f"  zero boxes: {zero}")
    print(f"  multiple boxes: {many}")
    print(f"  report: {args.csv}")

    if zero or many:
        print("\nImages needing attention:")
        for row in rows:
            if row["status"] != "ok":
                print(f"  {row['image']}: {row['box_count']} boxes, best_conf={row['best_conf']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
