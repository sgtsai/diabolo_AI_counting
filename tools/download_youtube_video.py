from __future__ import annotations

import argparse
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download a YouTube reference video with yt-dlp.")
    parser.add_argument("url", help="YouTube video URL.")
    parser.add_argument("--name", default="youtube_reference", help="Output filename prefix.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reference_videos")
    parser.add_argument(
        "--format",
        default="best[ext=mp4][vcodec!=none][height<=720]/best[ext=mp4][height<=720]",
        help="yt-dlp format selector. Default prefers a single ready-to-use MP4 stream to avoid ffmpeg merging.",
    )
    parser.add_argument(
        "--merge-best",
        action="store_true",
        help="Download best video+audio and merge to MP4. Requires ffmpeg.",
    )
    parser.add_argument("--audio-only", action="store_true", help="Download best raw audio only.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    try:
        import yt_dlp
    except ImportError as exc:
        raise SystemExit(
            "yt-dlp is not installed.\n"
            "Install it with:\n"
            "  python -m pip install yt-dlp\n"
            "Then rerun this script."
        ) from exc

    if args.audio_only:
        options = {
            "format": "bestaudio/best",
            "outtmpl": str(args.out_dir / f"{args.name}.%(ext)s"),
            "postprocessors": [],
        }
    elif args.merge_best:
        if shutil.which("ffmpeg") is None:
            raise SystemExit(
                "--merge-best requires ffmpeg, but ffmpeg is not installed.\n"
                "For frame labeling, run without --merge-best:\n"
                f"  python tools\\download_youtube_video.py \"{args.url}\" --name {args.name}\n"
                "That downloads a single MP4 stream suitable for extracting frames."
            )
        options = {
            "format": "bestvideo[height<=720]+bestaudio/best[height<=720]/best",
            "outtmpl": str(args.out_dir / f"{args.name}.%(ext)s"),
            "merge_output_format": "mp4",
            "postprocessors": [],
        }
    else:
        options = {
            "format": args.format,
            "outtmpl": str(args.out_dir / f"{args.name}.mp4"),
            "postprocessors": [],
        }

    with yt_dlp.YoutubeDL(options) as ydl:
        ydl.download([args.url])

    print(f"Downloaded to: {args.out_dir}")


if __name__ == "__main__":
    main()
