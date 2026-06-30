from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


@dataclass
class CountEvent:
    count: int
    left_cross_frame: int
    right_cross_frame: int
    validated_frame: int
    time: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze diabolo training speed and stick/hand height over time.")
    parser.add_argument("--pose-json", type=Path, default=ROOT / "runs" / "pose_predict" / "diabolo_pose_labels.json")
    parser.add_argument("--window-seconds", type=float, default=5.0, help="Time window for speed/position summaries.")
    parser.add_argument("--ground-y", type=float, default=0.92)
    parser.add_argument("--max-line-distance", type=float, default=0.28)
    parser.add_argument("--min-motion", type=float, default=0.006)
    parser.add_argument("--confirm-frames", type=int, default=3)
    parser.add_argument("--cooldown", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "training_report" / "summary.json")
    parser.add_argument("--csv", type=Path, default=ROOT / "runs" / "training_report" / "timeline.csv")
    parser.add_argument("--md", type=Path, default=ROOT / "runs" / "training_report" / "report.md")
    return parser.parse_args()


def load_pose(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"Missing pose JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def point(record: dict, name: str) -> tuple[float, float]:
    p = record["points"][name]
    return float(p["x"]), float(p["y"])


def side_of_line(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def distance_to_segment(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    vx, vy = b[0] - a[0], b[1] - a[1]
    wx, wy = p[0] - a[0], p[1] - a[1]
    length_sq = vx * vx + vy * vy
    if length_sq == 0:
        return math.hypot(p[0] - a[0], p[1] - a[1])
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / length_sq))
    proj = (a[0] + t * vx, a[1] + t * vy)
    return math.hypot(p[0] - proj[0], p[1] - proj[1])


def crossed(
    prev: tuple[float, float],
    curr: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
    direction: str,
    max_distance: float,
    min_motion: float,
) -> bool:
    if math.hypot(curr[0] - prev[0], curr[1] - prev[1]) < min_motion:
        return False
    if distance_to_segment(curr, a, b) > max_distance:
        return False
    prev_side = side_of_line(prev, a, b)
    curr_side = side_of_line(curr, a, b)
    if direction == "above_to_below":
        return prev_side < 0 and curr_side > 0
    if direction == "below_to_above":
        return prev_side > 0 and curr_side < 0
    raise ValueError(f"Unknown direction: {direction}")


def count_pose_cycles(records: list[dict], fps: float, args: argparse.Namespace) -> list[CountEvent]:
    state = "WAIT_LINE1"
    previous: tuple[float, float] | None = None
    pending_left_frame: int | None = None
    pending_right_frame: int | None = None
    validation: list[tuple[float, float]] = []
    cooldown_until = -1
    events: list[CountEvent] = []

    for record in records:
        frame = int(record["frame"])
        diabolo = point(record, "diabolo")
        line1_a = point(record, "left_stick")
        line1_b = point(record, "left_side_leg")
        line2_a = point(record, "right_stick")
        line2_b = point(record, "right_side_leg")

        if frame <= cooldown_until:
            previous = diabolo
            continue

        if state == "VALIDATE":
            validation.append(diabolo)
            fallen = any(candidate[1] >= args.ground_y for candidate in validation)
            if fallen:
                state = "WAIT_LINE1"
                validation = []
            elif len(validation) >= args.confirm_frames:
                events.append(
                    CountEvent(
                        count=len(events) + 1,
                        left_cross_frame=pending_left_frame or frame,
                        right_cross_frame=pending_right_frame or frame,
                        validated_frame=frame,
                        time=frame / fps,
                    )
                )
                cooldown_until = frame + args.cooldown
                state = "WAIT_LINE1"
                validation = []
            previous = diabolo
            continue

        if previous is None:
            previous = diabolo
            continue

        # Pose mode uses stick->leg line orientation, so line1 is above_to_below.
        if state == "WAIT_LINE1" and crossed(previous, diabolo, line1_a, line1_b, "above_to_below", args.max_line_distance, args.min_motion):
            pending_left_frame = frame
            state = "WAIT_LINE2"
        elif state == "WAIT_LINE2" and crossed(previous, diabolo, line2_a, line2_b, "above_to_below", args.max_line_distance, args.min_motion):
            pending_right_frame = frame
            validation = []
            state = "VALIDATE"

        previous = diabolo

    return events


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def stdev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    avg = mean(values)
    return math.sqrt(sum((value - avg) ** 2 for value in values) / (len(values) - 1))


def slope_per_second(samples: list[tuple[float, float]]) -> float:
    if len(samples) < 2:
        return 0.0
    xs = [sample[0] for sample in samples]
    ys = [sample[1] for sample in samples]
    x_avg = mean(xs)
    y_avg = mean(ys)
    denom = sum((x - x_avg) ** 2 for x in xs)
    if denom == 0:
        return 0.0
    return sum((x - x_avg) * (y - y_avg) for x, y in samples) / denom


def build_timeline(records: list[dict], events: list[CountEvent], fps: float, duration: float, window: float) -> list[dict]:
    rows: list[dict] = []
    event_times = [event.time for event in events]
    start = 0.0
    baseline_right_y: float | None = None
    baseline_left_y: float | None = None
    while start < duration:
        end = min(duration, start + window)
        window_events = [time for time in event_times if start <= time < end]
        window_records = [record for record in records if start <= int(record["frame"]) / fps < end]
        right_y = [point(record, "right_stick")[1] for record in window_records]
        left_y = [point(record, "left_stick")[1] for record in window_records]
        right_x = [point(record, "right_stick")[0] for record in window_records]
        left_x = [point(record, "left_stick")[0] for record in window_records]
        right_y_avg = mean(right_y)
        left_y_avg = mean(left_y)
        if baseline_right_y is None:
            baseline_right_y = right_y_avg
        if baseline_left_y is None:
            baseline_left_y = left_y_avg
        seconds = max(0.001, end - start)
        rows.append(
            {
                "start_s": round(start, 3),
                "end_s": round(end, 3),
                "count": len(window_events),
                "loops_per_sec": round(len(window_events) / seconds, 3),
                "right_stick_y_avg": round(right_y_avg, 4),
                "left_stick_y_avg": round(left_y_avg, 4),
                "right_stick_y_change_from_first": round(right_y_avg - baseline_right_y, 4),
                "left_stick_y_change_from_first": round(left_y_avg - baseline_left_y, 4),
                "right_stick_x_avg": round(mean(right_x), 4),
                "left_stick_x_avg": round(mean(left_x), 4),
                "right_stick_y_std": round(stdev(right_y), 4),
                "left_stick_y_std": round(stdev(left_y), 4),
            }
        )
        start += window
    return rows


def summarize(records: list[dict], events: list[CountEvent], fps: float, duration: float, timeline: list[dict]) -> dict:
    event_times = [event.time for event in events]
    intervals = [b - a for a, b in zip(event_times, event_times[1:])]
    right_samples = [(int(record["frame"]) / fps, point(record, "right_stick")[1]) for record in records]
    left_samples = [(int(record["frame"]) / fps, point(record, "left_stick")[1]) for record in records]
    first_half = [row["loops_per_sec"] for row in timeline[: max(1, len(timeline) // 2)]]
    second_half = [row["loops_per_sec"] for row in timeline[max(1, len(timeline) // 2) :]]
    first_speed = mean(first_half)
    second_speed = mean(second_half)
    speed_change_pct = ((second_speed - first_speed) / first_speed * 100) if first_speed else 0.0
    speed_decay_pct = max(0.0, -speed_change_pct)

    return {
        "duration_s": round(duration, 3),
        "total_count": len(events),
        "average_loops_per_sec": round(len(events) / duration, 3) if duration else 0,
        "best_window_loops_per_sec": max((row["loops_per_sec"] for row in timeline), default=0),
        "worst_window_loops_per_sec": min((row["loops_per_sec"] for row in timeline), default=0),
        "first_half_loops_per_sec": round(first_speed, 3),
        "second_half_loops_per_sec": round(second_speed, 3),
        "speed_change_pct": round(speed_change_pct, 2),
        "speed_decay_pct": round(speed_decay_pct, 2),
        "cycle_interval_avg_s": round(mean(intervals), 3),
        "cycle_interval_std_s": round(stdev(intervals), 3),
        "right_stick_y_slope_per_s": round(slope_per_second(right_samples), 5),
        "left_stick_y_slope_per_s": round(slope_per_second(left_samples), 5),
        "right_stick_trend": trend_text(slope_per_second(right_samples)),
        "left_stick_trend": trend_text(slope_per_second(left_samples)),
    }


def trend_text(slope: float) -> str:
    if slope > 0.003:
        return "moving lower over time"
    if slope < -0.003:
        return "moving higher over time"
    return "mostly stable"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, summary: dict, timeline: list[dict], events: list[CountEvent]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Diabolo Training Report",
        "",
        "## Summary",
        "",
        f"- Total count: {summary['total_count']}",
        f"- Duration: {summary['duration_s']} s",
        f"- Average speed: {summary['average_loops_per_sec']} loops/s",
        f"- Speed change from first half to second half: {summary['speed_change_pct']}%",
        f"- Speed decay: {summary['speed_decay_pct']}%",
        f"- Right stick trend: {summary['right_stick_trend']} ({summary['right_stick_y_slope_per_s']} normalized y/s)",
        f"- Left stick trend: {summary['left_stick_trend']} ({summary['left_stick_y_slope_per_s']} normalized y/s)",
        f"- Cycle interval avg/std: {summary['cycle_interval_avg_s']} / {summary['cycle_interval_std_s']} s",
        "",
        "## Timeline",
        "",
        "| Time | Count | Loops/s | Right y | Right y change | Left y | Left y change |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in timeline:
        lines.append(
            f"| {row['start_s']:.1f}-{row['end_s']:.1f}s | {row['count']} | {row['loops_per_sec']} | {row['right_stick_y_avg']} | {row['right_stick_y_change_from_first']} | {row['left_stick_y_avg']} | {row['left_stick_y_change_from_first']} |"
        )
    lines.extend(["", "## Count Events", "", ", ".join(f"{event.time:.2f}s" for event in events) or "No events"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    payload = load_pose(args.pose_json)
    fps = float(payload.get("fps") or 30)
    records = sorted(payload.get("detections", []), key=lambda record: int(record["frame"]))
    if not records:
        raise SystemExit("No pose detections found.")
    duration = max(float(payload.get("frames") or 0) / fps, int(records[-1]["frame"]) / fps)
    events = count_pose_cycles(records, fps, args)
    timeline = build_timeline(records, events, fps, duration, args.window_seconds)
    summary = summarize(records, events, fps, duration, timeline)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "summary": summary,
                "events": [asdict(event) for event in events],
                "timeline": timeline,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    write_csv(args.csv, timeline)
    write_markdown(args.md, summary, timeline, events)

    print("Training report written")
    print(f"  summary: {args.out}")
    print(f"  timeline csv: {args.csv}")
    print(f"  markdown: {args.md}")
    print(f"  total count: {summary['total_count']}")
    print(f"  speed change: {summary['speed_change_pct']}%")
    print(f"  speed decay: {summary['speed_decay_pct']}%")
    print(f"  right stick: {summary['right_stick_trend']}")
    print(f"  left stick: {summary['left_stick_trend']}")


if __name__ == "__main__":
    main()
