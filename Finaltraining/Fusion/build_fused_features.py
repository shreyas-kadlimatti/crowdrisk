from pathlib import Path
import pandas as pd


# ============================================================
# PATHS
# ============================================================

# final-project/
# └── Finaltraining/
#     └── Fusion/
#         └── build_fused_features.py
#
# parents[0] = Fusion
# parents[1] = Finaltraining
# parents[2] = final-project

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CSRNET_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "csrnet_features"
    / "csrnet_features.csv"
)

FLOW_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "optical_flow"
    / "motion_features.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "fused_features"
OUTPUT_FILE = OUTPUT_DIR / "fused_features.csv"


# ============================================================
# LOAD DATA
# ============================================================

print("Loading CSRNet features...")
csrnet_df = pd.read_csv(CSRNET_FILE)

print("Loading Optical Flow features...")
flow_df = pd.read_csv(FLOW_FILE)


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required_csrnet_columns = {
    "frame",
    "count",
    "delta_count"
}

required_flow_columns = {
    "frame_pair",
    "mean_acceleration",
    "mean_divergence",
    "scene_change",
    "motion_entropy"
}

missing_csrnet = required_csrnet_columns - set(csrnet_df.columns)
missing_flow = required_flow_columns - set(flow_df.columns)

if missing_csrnet:
    raise ValueError(
        f"Missing CSRNet columns: {sorted(missing_csrnet)}"
    )

if missing_flow:
    raise ValueError(
        f"Missing Optical Flow columns: {sorted(missing_flow)}"
    )


print(f"CSRNet rows      : {len(csrnet_df)}")
print(f"Optical Flow rows: {len(flow_df)}")


# ============================================================
# CREATE FRAME LOOKUP
# ============================================================

# This allows us to quickly find CSRNet information
# for any frame.

csrnet_lookup = csrnet_df.set_index("frame")


# ============================================================
# ALIGN CSRNET WITH OPTICAL FLOW
# ============================================================

fused_rows = []

missing_frames = []

for _, flow_row in flow_df.iterrows():

    frame_pair = flow_row["frame_pair"]

    # Example:
    # seq_000001.jpg-seq_000002.jpg
    #
    # Split into:
    # start_frame = seq_000001.jpg
    # end_frame   = seq_000002.jpg

    try:
        start_frame, end_frame = frame_pair.split("-", 1)
    except ValueError:
        raise ValueError(
            f"Invalid frame_pair format: {frame_pair}"
        )

    # Check whether both frames exist in CSRNet CSV
    if start_frame not in csrnet_lookup.index:
        missing_frames.append(start_frame)
        continue

    if end_frame not in csrnet_lookup.index:
        missing_frames.append(end_frame)
        continue

    start_data = csrnet_lookup.loc[start_frame]
    end_data = csrnet_lookup.loc[end_frame]

    # --------------------------------------------------------
    # IMPORTANT ALIGNMENT
    # --------------------------------------------------------
    #
    # For F1 -> F2:
    #
    # count       = CSRNet count at F1
    # delta_count = CSRNet delta at F2
    #
    # because:
    #
    # delta_count(F2) = count(F2) - count(F1)
    #

    fused_rows.append({
        "frame_pair": frame_pair,

        "count": start_data["count"],

        "delta_count": end_data["delta_count"],

        "mean_acceleration": flow_row["mean_acceleration"],

        "mean_divergence": flow_row["mean_divergence"],

        "scene_change": flow_row["scene_change"],

        "motion_entropy": flow_row["motion_entropy"]
    })


# ============================================================
# CREATE FUSED DATAFRAME
# ============================================================

fused_df = pd.DataFrame(fused_rows)


# ============================================================
# VALIDATION
# ============================================================

if fused_df.empty:
    raise RuntimeError(
        "No fused rows were created. Check frame names and CSV files."
    )

print("\nFusion completed.")

print(f"Fused rows: {len(fused_df)}")

if missing_frames:
    unique_missing = sorted(set(missing_frames))

    print(
        f"WARNING: {len(unique_missing)} unique frames "
        f"were missing from CSRNet features."
    )

    print("First few missing frames:")
    for frame in unique_missing[:10]:
        print(f"  {frame}")


# ============================================================
# CHECK DELTA COUNT CONSISTENCY
# ============================================================

delta_errors = []

for _, row in flow_df.iterrows():

    frame_pair = row["frame_pair"]

    try:
        start_frame, end_frame = frame_pair.split("-", 1)
    except ValueError:
        continue

    if (
        start_frame not in csrnet_lookup.index
        or end_frame not in csrnet_lookup.index
    ):
        continue

    start_count = csrnet_lookup.loc[start_frame, "count"]
    end_count = csrnet_lookup.loc[end_frame, "count"]

    expected_delta = end_count - start_count

    actual_delta = csrnet_lookup.loc[end_frame, "delta_count"]

    error = abs(expected_delta - actual_delta)

    delta_errors.append(error)


if delta_errors:

    max_delta_error = max(delta_errors)

    print(
        f"\nMaximum CSRNet delta consistency error: "
        f"{max_delta_error:.10f}"
    )

    if max_delta_error > 1e-5:
        print(
            "WARNING: delta_count does not perfectly match "
            "count difference."
        )
    else:
        print("CSRNet delta_count consistency: PASS")


# ============================================================
# SAVE
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

fused_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print("\n========================================")
print("FEATURE FUSION SUMMARY")
print("========================================")

print(f"CSRNet rows       : {len(csrnet_df)}")
print(f"Optical Flow rows : {len(flow_df)}")
print(f"Fused rows        : {len(fused_df)}")

print("\nFused columns:")
for column in fused_df.columns:
    print(f"  - {column}")

print("\nFirst 5 fused rows:")
print(fused_df.head().to_string(index=False))

print("\nOutput saved to:")
print(OUTPUT_FILE)

print("========================================")