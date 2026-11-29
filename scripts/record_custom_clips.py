"""Record or register labeled custom webcam/video clips for CrowdRisk retraining.

Creates a clean manifest at datasets/custom/manifest.csv with session-level
metadata so train/validation/test splits never leak overlapping windows.

Example usage:
  .venv/bin/python scripts/record_custom_clips.py --mode webcam --label NORMAL --activity hand_gestures --duration 12 --session-id cam_gestures_01
  .venv/bin/python scripts/record_custom_clips.py --mode register --video path/to/clip.mp4 --label NORMAL --activity walking --session-id walk_01
"""

from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
CUSTOM_DIR = ROOT / "datasets" / "custom"
CLIPS_DIR = CUSTOM_DIR / "clips"
MANIFEST_PATH = CUSTOM_DIR / "manifest.csv"

MANIFEST_FIELDS = [
    "session_id",
    "clip_path",
    "label",
    "activity",
    "source_type",
    "camera_index",
    "fps",
    "frame_count",
    "recorded_at",
]


def _append_manifest(row: dict) -> None:
    CUSTOM_DIR.mkdir(parents=True, exist_ok=True)
    write_header = not MANIFEST_PATH.exists()
    with open(MANIFEST_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def record_webcam_clip(
    camera_index: int,
    label: str,
    activity: str,
    session_id: str,
    duration_sec: float,
    target_fps: float,
) -> None:
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CLIPS_DIR / f"{session_id}_{label.lower()}_{activity}.mp4"
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Unable to open webcam index {camera_index}. Check macOS camera permissions."
        )

    ok, first = cap.read()
    if not ok or first is None:
        cap.release()
        raise RuntimeError("Webcam opened but failed to read initial frame.")

    h, w = first.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, target_fps, (w, h))
    writer.write(first)
    count = 1
    t_start = time.perf_counter()
    interval = 1.0 / target_fps

    print(f"Recording {duration_sec:.1f}s clip ({label} / {activity}) -> {out_path}")
    try:
        while (time.perf_counter() - t_start) < duration_sec:
            t_frame = time.perf_counter()
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            writer.write(frame)
            count += 1
            spent = time.perf_counter() - t_frame
            if interval - spent > 0:
                time.sleep(interval - spent)
    finally:
        writer.release()
        cap.release()

    _append_manifest(
        {
            "session_id": session_id,
            "clip_path": str(out_path.relative_to(ROOT)),
            "label": label,
            "activity": activity,
            "source_type": "webcam",
            "camera_index": camera_index,
            "fps": round(target_fps, 2),
            "frame_count": count,
            "recorded_at": datetime.now().isoformat(timespec="seconds"),
        }
    )
    print(f"Saved {count} frames and registered session '{session_id}' in {MANIFEST_PATH}")


def register_video(
    video_path: Path, label: str, activity: str, session_id: str
) -> None:
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    try:
        rel = str(video_path.resolve().relative_to(ROOT))
    except ValueError:
        rel = str(video_path.resolve())

    _append_manifest(
        {
            "session_id": session_id,
            "clip_path": rel,
            "label": label,
            "activity": activity,
            "source_type": "uploaded_file",
            "camera_index": "",
            "fps": round(fps, 2),
            "frame_count": frames,
            "recorded_at": datetime.now().isoformat(timespec="seconds"),
        }
    )
    print(f"Registered {rel} ({frames} frames) as {label}/{activity} in {MANIFEST_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Record or register labeled custom CrowdRisk clips.")
    parser.add_argument("--mode", choices=["webcam", "register"], required=True)
    parser.add_argument("--label", choices=["NORMAL", "RISK"], required=True)
    parser.add_argument(
        "--activity",
        default="ordinary_movement",
        help="e.g. standing_still, hand_gestures, talking, walking, dancing, simulated_abnormal",
    )
    parser.add_argument("--session-id", required=True, help="Unique recording session ID for leakage-free splitting")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--duration", type=float, default=12.0)
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--video", type=str, default=None, help="Path to video when --mode register")
    args = parser.parse_args()

    if args.mode == "webcam":
        record_webcam_clip(
            args.camera_index, args.label, args.activity, args.session_id, args.duration, args.fps
        )
    else:
        if not args.video:
            raise ValueError("--video is required when --mode register")
        register_video(Path(args.video), args.label, args.activity, args.session_id)


if __name__ == "__main__":
    main()
