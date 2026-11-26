import cv2
from pathlib import Path


# ============================================================
# UMN FRAME EXTRACTION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

VIDEO_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "UMN"
    / "Crowd-Activity-All.avi"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "UMN"
    / "frames"
)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 60)
    print("          UMN FRAME EXTRACTION")
    print("=" * 60)

    # --------------------------------------------------------
    # Validate video
    # --------------------------------------------------------

    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(
            f"\nUMN video not found:\n{VIDEO_PATH}"
        )

    print("Video:", VIDEO_PATH)

    # --------------------------------------------------------
    # Create output directory
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Output directory:", OUTPUT_DIR)

    # --------------------------------------------------------
    # Open video
    # --------------------------------------------------------

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video:\n{VIDEO_PATH}"
        )

    # --------------------------------------------------------
    # Video information
    # --------------------------------------------------------

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    print("\nVideo information:")
    print("Total frames :", total_frames)
    print("FPS          :", fps)
    print("Resolution   :", f"{width} x {height}")

    # --------------------------------------------------------
    # Extract frames
    # --------------------------------------------------------

    frame_id = 0

    while True:

        success, frame = cap.read()

        if not success:
            break

        output_path = (
            OUTPUT_DIR
            / f"frame_{frame_id:05d}.jpg"
        )

        saved = cv2.imwrite(
            str(output_path),
            frame
        )

        if not saved:
            raise RuntimeError(
                f"Failed to save frame:\n{output_path}"
            )

        frame_id += 1

        # Progress every 500 frames
        if frame_id % 500 == 0:
            print(
                f"Extracted: {frame_id}/{total_frames}"
            )

    # --------------------------------------------------------
    # Release video
    # --------------------------------------------------------

    cap.release()

    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("       FRAME EXTRACTION COMPLETE")
    print("=" * 60)

    print("Frames extracted:", frame_id)
    print("Expected frames :", 7739)
    print("Output directory:", OUTPUT_DIR)

    if frame_id == 7739:
        print("\nSUCCESS: Exactly 7739 frames extracted.")
    else:
        print(
            f"\nWARNING: Expected 7739 frames, "
            f"but extracted {frame_id}."
        )

    print("=" * 60)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()