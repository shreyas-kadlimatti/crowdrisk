import cv2
from pathlib import Path
import numpy as np
import math

# ============================================================
# UMN TIMELINE INSPECTION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

VIDEO_PATH = PROJECT_ROOT / "datasets" / "UMN" / "Crowd-Activity-All.avi"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "umn_risk" / "inspection" / "timelines"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not VIDEO_PATH.exists():
    raise FileNotFoundError(
        f"\nVideo not found:\n{VIDEO_PATH}\n"
    )

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Could not open UMN video.")

fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

duration = frame_count / fps

print("\n========================================")
print("       UMN TIMELINE INSPECTION")
print("========================================")
print(f"Resolution : {width} x {height}")
print(f"FPS        : {fps}")
print(f"Frames     : {frame_count}")
print(f"Duration   : {duration:.2f} seconds")
print("========================================\n")


# ============================================================
# SETTINGS
# ============================================================

# One sheet covers approximately 30 seconds
SEGMENT_SECONDS = 30

# 20 samples per sheet
SAMPLES_PER_SEGMENT = 20

THUMB_WIDTH = 320
THUMB_HEIGHT = 240

COLS = 4
ROWS = 5


# ============================================================
# CREATE TIMELINE SHEETS
# ============================================================

num_segments = math.ceil(duration / SEGMENT_SECONDS)

print(f"Creating {num_segments} timeline sheets...\n")

for segment_idx in range(num_segments):

    start_time = segment_idx * SEGMENT_SECONDS
    end_time = min(
        (segment_idx + 1) * SEGMENT_SECONDS,
        duration
    )

    start_frame = int(start_time * fps)
    end_frame = min(
        int(end_time * fps),
        frame_count - 1
    )

    sample_frames = np.linspace(
        start_frame,
        end_frame,
        SAMPLES_PER_SEGMENT,
        dtype=int
    )

    thumbnails = []

    for frame_number in sample_frames:

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(frame_number)
        )

        ret, frame = cap.read()

        if not ret:
            continue

        frame = cv2.resize(
            frame,
            (THUMB_WIDTH, THUMB_HEIGHT)
        )

        timestamp = frame_number / fps

        # ----------------------------------------------------
        # Frame number
        # ----------------------------------------------------

        cv2.rectangle(
            frame,
            (0, 0),
            (320, 55),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            frame,
            f"Frame: {frame_number}",
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Time: {timestamp:.2f}s",
            (8, 47),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        thumbnails.append(frame)

    # ========================================================
    # CREATE SHEET
    # ========================================================

    sheet = np.zeros(
        (
            ROWS * THUMB_HEIGHT,
            COLS * THUMB_WIDTH,
            3
        ),
        dtype=np.uint8
    )

    for i, thumbnail in enumerate(thumbnails):

        row = i // COLS
        col = i % COLS

        sheet[
            row * THUMB_HEIGHT:(row + 1) * THUMB_HEIGHT,
            col * THUMB_WIDTH:(col + 1) * THUMB_WIDTH
        ] = thumbnail

    output_path = (
        OUTPUT_DIR /
        f"timeline_{segment_idx + 1:02d}_"
        f"{start_time:.0f}s_{end_time:.0f}s.jpg"
    )

    cv2.imwrite(
        str(output_path),
        sheet
    )

    print(
        f"Created: {output_path.name}"
    )


cap.release()

print("\n========================================")
print("TIMELINE INSPECTION COMPLETE")
print("========================================")
print(f"Output folder:\n{OUTPUT_DIR}")
print("\nOpen the timeline images and inspect:")
print("1. Scene changes")
print("2. New crowd sequence")
print("3. Normal → running/escape transition")
print("========================================")