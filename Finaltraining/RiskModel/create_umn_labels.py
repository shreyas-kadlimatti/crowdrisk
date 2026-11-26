import csv
from pathlib import Path

# ============================================================
# UMN FRAME-LEVEL LABEL GENERATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "umn_risk" / "labels"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FRAME_LABELS_CSV = OUTPUT_DIR / "umn_frame_labels.csv"
SEQUENCE_INFO_CSV = OUTPUT_DIR / "umn_sequence_info.csv"


# ============================================================
# UMN 11 SEQUENCES
#
# abnormal_start_local = first frame considered ABNORMAL/RISK
#
# Frames before abnormal_start_local -> NORMAL
# abnormal_start_local onwards       -> RISK
# ============================================================

SEQUENCES = [
    # id, scene, start_global, end_global, abnormal_start_local
    (1,  "Lawn",   0,    624,  484),
    (2,  "Lawn",   625,  1452, 665),
    (3,  "Indoor", 1453, 2001, 303),
    (4,  "Indoor", 2002, 2686, 563),
    (5,  "Indoor", 2687, 3455, 492),
    (6,  "Indoor", 3456, 4034, 450),
    (7,  "Indoor", 4035, 4929, 734),
    (8,  "Indoor", 4930, 5596, 454),
    (9,  "Plaza",  5597, 6254, 551),
    (10, "Plaza",  6255, 6931, 570),
    (11, "Plaza",  6932, 7738, 717),
]


# ============================================================
# CREATE FRAME LABEL CSV
# ============================================================

frame_rows = []
sequence_rows = []

for sequence_id, scene, start_global, end_global, abnormal_local in SEQUENCES:

    abnormal_global = start_global + abnormal_local

    normal_frames = 0
    risk_frames = 0

    for frame_id in range(start_global, end_global + 1):

        if frame_id < abnormal_global:
            label = "NORMAL"
            normal_frames += 1
        else:
            label = "RISK"
            risk_frames += 1

        frame_rows.append({
            "sequence_id": sequence_id,
            "scene": scene,
            "frame_id": frame_id,
            "label": label
        })

    sequence_rows.append({
        "sequence_id": sequence_id,
        "scene": scene,
        "start_frame": start_global,
        "end_frame": end_global,
        "abnormal_start_local": abnormal_local,
        "abnormal_start_global": abnormal_global,
        "normal_frames": normal_frames,
        "risk_frames": risk_frames
    })


# ============================================================
# WRITE FRAME LABEL CSV
# ============================================================

with open(FRAME_LABELS_CSV, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "sequence_id",
            "scene",
            "frame_id",
            "label"
        ]
    )

    writer.writeheader()
    writer.writerows(frame_rows)


# ============================================================
# WRITE SEQUENCE SUMMARY CSV
# ============================================================

with open(SEQUENCE_INFO_CSV, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "sequence_id",
            "scene",
            "start_frame",
            "end_frame",
            "abnormal_start_local",
            "abnormal_start_global",
            "normal_frames",
            "risk_frames"
        ]
    )

    writer.writeheader()
    writer.writerows(sequence_rows)


# ============================================================
# SUMMARY
# ============================================================

print("\n========================================")
print("       UMN LABEL GENERATION COMPLETE")
print("========================================")

print(f"Total frames : {len(frame_rows)}")
print(f"Sequences    : {len(SEQUENCES)}")

total_normal = sum(
    1 for row in frame_rows if row["label"] == "NORMAL"
)

total_risk = sum(
    1 for row in frame_rows if row["label"] == "Risk"
)

print(f"NORMAL frames: {total_normal}")
print(f"RISK frames  : {total_risk}")

print("\nCreated files:")
print(FRAME_LABELS_CSV)
print(SEQUENCE_INFO_CSV)

print("========================================")