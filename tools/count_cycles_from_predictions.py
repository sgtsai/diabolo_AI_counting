from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Detection:
    frame: int
    x: float
    y: float
    w: float
    h: float
    conf: float
    path: str


@dataclass
class CountEvent:
    count: int
    left_cross_frame: int
    right_cross_frame: int
    validated_frame: int
    reason: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Count diabolo cycles from YOLO prediction labels.")
    parser.add_argument("--labels", type=Path, default=ROOT / "runs" / "predict" / "diabolo" / "labels")
    parser.add_argument("--left-stick", default=None, help="Normalized point x,y for left-hand stick/wire side.")
    parser.add_argument("--right-stick", default=None, help="Normalized point x,y for right-hand stick/wire side.")
    parser.add_argument("--leg", default=None, help="Normalized point x,y for leg/foot reference.")
    parser.add_argument("--line1", default=None, help="Preferred mode: first gate line as x1,y1,x2,y2.")
    parser.add_argument("--line2", default=None, help="Preferred mode: second gate line as x1,y1,x2,y2.")
    parser.add_argument("--line1-direction", default="below_to_above", choices=["below_to_above", "above_to_below"])
    parser.add_argument("--line2-direction", default="above_to_below", choices=["below_to_above", "above_to_below"])
    parser.add_argument("--ground-y", type=float, default=0.92, help="Normalized y. If diabolo center goes below this after right crossing, reject count.")
    parser.add_argument("--max-line-distance", type=float, default=0.16, help="Max normalized distance from center to line segment for a crossing.")
    parser.add_argument("--min-motion", type=float, default=0.015, help="Minimum normalized movement between frames to count a crossing.")
    parser.add_argument("--confirm-frames", type=int, default=5, help="Frames to check after right crossing before confirming count.")
    parser.add_argument("--cooldown", type=int, default=8, help="Frames after a count before listening again.")
    parser.add_argument("--fill-gaps", type=int, default=0, help="Linearly interpolate missing detections for gaps up to this many frames.")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "counting" / "cycle_events.json")
    parser.add_argument("--csv", type=Path, default=ROOT / "runs" / "counting" / "cycle_trace.csv")
    return parser.parse_args()


def parse_point(text: str) -> tuple[float, float]:
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Expected x,y point, got: {text}")
    x, y = float(parts[0]), float(parts[1])
    if not (0 <= x <= 1 and 0 <= y <= 1):
        raise argparse.ArgumentTypeError(f"Point must be normalized 0..1, got: {text}")
    return x, y


def parse_line(text: str) -> tuple[tuple[float, float], tuple[float, float]]:
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(f"Expected x1,y1,x2,y2 line, got: {text}")
    values = [float(part) for part in parts]
    if any(value < 0 or value > 1 for value in values):
        raise argparse.ArgumentTypeError(f"Line coordinates must be normalized 0..1, got: {text}")
    return (values[0], values[1]), (values[2], values[3])


def frame_number(path: Path) -> int | None:
    match = re.search(r"frame_(\d+)", path.stem)
    if match:
        return int(match.group(1))
    match = re.search(r"_(\d+)$", path.stem)
    if match:
        return int(match.group(1))
    return None


def load_detections(label_dir: Path) -> list[Detection]:
    detections: list[Detection] = []
    for path in sorted(label_dir.glob("*.txt")):
        frame = frame_number(path)
        if frame is None:
            continue
        lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            continue

        best: Detection | None = None
        for line in lines:
            parts = line.split()
            if len(parts) < 5:
                continue
            conf = float(parts[5]) if len(parts) >= 6 else 1.0
            det = Detection(
                frame=frame,
                x=float(parts[1]),
                y=float(parts[2]),
                w=float(parts[3]),
                h=float(parts[4]),
                conf=conf,
                path=str(path),
            )
            if best is None or det.conf > best.conf:
                best = det
        if best is not None:
            detections.append(best)
    return sorted(detections, key=lambda det: det.frame)


def fill_detection_gaps(detections: list[Detection], max_gap: int) -> list[Detection]:
    if max_gap <= 0 or len(detections) < 2:
        return detections

    filled: list[Detection] = []
    for prev, curr in zip(detections, detections[1:]):
        filled.append(prev)
        gap = curr.frame - prev.frame
        missing = gap - 1
        if 0 < missing <= max_gap:
            for step in range(1, gap):
                ratio = step / gap
                filled.append(
                    Detection(
                        frame=prev.frame + step,
                        x=prev.x + (curr.x - prev.x) * ratio,
                        y=prev.y + (curr.y - prev.y) * ratio,
                        w=prev.w + (curr.w - prev.w) * ratio,
                        h=prev.h + (curr.h - prev.h) * ratio,
                        conf=min(prev.conf, curr.conf),
                        path="interpolated",
                    )
                )
    filled.append(detections[-1])
    return sorted(filled, key=lambda det: det.frame)


def side_of_line(point: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    px, py = point
    ax, ay = a
    bx, by = b
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


def distance_to_segment(point: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    px, py = point
    ax, ay = a
    bx, by = b
    vx, vy = bx - ax, by - ay
    wx, wy = px - ax, py - ay
    length_sq = vx * vx + vy * vy
    if length_sq == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / length_sq))
    proj_x = ax + t * vx
    proj_y = ay + t * vy
    return math.hypot(px - proj_x, py - proj_y)


def crossed(
    prev: Detection,
    curr: Detection,
    a: tuple[float, float],
    b: tuple[float, float],
    direction: str,
    max_distance: float,
    min_motion: float,
) -> bool:
    prev_point = (prev.x, prev.y)
    curr_point = (curr.x, curr.y)
    movement = math.hypot(curr.x - prev.x, curr.y - prev.y)
    if movement < min_motion:
        return False
    if distance_to_segment(curr_point, a, b) > max_distance:
        return False
    prev_side = side_of_line(prev_point, a, b)
    curr_side = side_of_line(curr_point, a, b)
    if direction == "below_to_above":
        return prev_side > 0 and curr_side < 0
    if direction == "above_to_below":
        return prev_side < 0 and curr_side > 0
    raise ValueError(f"Unknown direction: {direction}")


def count_cycles(args: argparse.Namespace, detections: list[Detection]) -> tuple[list[CountEvent], list[dict[str, object]]]:
    if args.line1 and args.line2:
        line1_a, line1_b = parse_line(args.line1)
        line2_a, line2_b = parse_line(args.line2)
        line1_direction = args.line1_direction
        line2_direction = args.line2_direction
    else:
        if not (args.left_stick and args.right_stick and args.leg):
            raise SystemExit("Provide either --line1/--line2 or all of --left-stick, --right-stick, and --leg.")
        left_stick = parse_point(args.left_stick)
        right_stick = parse_point(args.right_stick)
        leg = parse_point(args.leg)
        line1_a, line1_b = left_stick, leg
        line2_a, line2_b = right_stick, leg
        line1_direction = "below_to_above"
        line2_direction = "above_to_below"

    state = "WAIT_LEFT_CROSS"
    pending_left_frame: int | None = None
    pending_right_frame: int | None = None
    cooldown_until = -1
    events: list[CountEvent] = []
    trace: list[dict[str, object]] = []

    by_frame = {det.frame: det for det in detections}
    frames = [det.frame for det in detections]
    for i in range(1, len(detections)):
        prev = detections[i - 1]
        curr = detections[i]
        action = ""

        if curr.frame <= cooldown_until:
            trace.append({"frame": curr.frame, "state": state, "x": curr.x, "y": curr.y, "action": "cooldown"})
            continue

        if state == "WAIT_LEFT_CROSS":
            if crossed(prev, curr, line1_a, line1_b, line1_direction, args.max_line_distance, args.min_motion):
                pending_left_frame = curr.frame
                state = "WAIT_RIGHT_CROSS"
                action = "line1_cross"

        elif state == "WAIT_RIGHT_CROSS":
            if crossed(prev, curr, line2_a, line2_b, line2_direction, args.max_line_distance, args.min_motion):
                pending_right_frame = curr.frame
                state = "VALIDATE_NOT_FALLEN"
                action = "line2_cross"

        elif state == "VALIDATE_NOT_FALLEN":
            assert pending_left_frame is not None
            assert pending_right_frame is not None
            check_frames = [frame for frame in frames if pending_right_frame < frame <= pending_right_frame + args.confirm_frames]
            fallen = any(by_frame[frame].y >= args.ground_y for frame in check_frames)
            if fallen:
                state = "WAIT_LEFT_CROSS"
                pending_left_frame = None
                pending_right_frame = None
                action = "reject_fallen"
            elif curr.frame >= pending_right_frame + args.confirm_frames:
                event = CountEvent(
                    count=len(events) + 1,
                    left_cross_frame=pending_left_frame,
                    right_cross_frame=pending_right_frame,
                    validated_frame=curr.frame,
                    reason="line1 crossed, line2 crossed, not fallen",
                )
                events.append(event)
                cooldown_until = curr.frame + args.cooldown
                state = "WAIT_LEFT_CROSS"
                pending_left_frame = None
                pending_right_frame = None
                action = f"count_{event.count}"

        trace.append({"frame": curr.frame, "state": state, "x": curr.x, "y": curr.y, "action": action})

    return events, trace


def main() -> None:
    args = parse_args()
    detections = load_detections(args.labels)
    raw_detection_count = len(detections)
    detections = fill_detection_gaps(detections, args.fill_gaps)
    if len(detections) < 2:
        raise SystemExit(f"Need at least 2 detections in {args.labels}")

    events, trace = count_cycles(args, detections)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps([asdict(event) for event in events], indent=2), encoding="utf-8")
    with args.csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["frame", "state", "x", "y", "action"])
        writer.writeheader()
        writer.writerows(trace)

    print("Cycle count summary")
    print(f"  labels: {args.labels}")
    print(f"  detections: {len(detections)} ({raw_detection_count} raw)")
    print(f"  count: {len(events)}")
    print(f"  events: {args.out}")
    print(f"  trace:  {args.csv}")


if __name__ == "__main__":
    main()
