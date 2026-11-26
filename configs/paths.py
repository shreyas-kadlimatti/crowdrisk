from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
PART_A_CHECKPOINT = CHECKPOINTS_DIR / "partA" / "best_csrnet_A_mae.pth"
PART_B_CHECKPOINT = CHECKPOINTS_DIR / "partB" / "best_csrnet_b_mae.pth"
MALL_DATASET_DIR = PROJECT_ROOT / "mall_dataset copy" / "frames"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
DENSITY_MAP_DIR = OUTPUT_DIR / "density_maps"
VISUALIZATION_DIR = OUTPUT_DIR / "visualizations"
COUNTS_DIR = OUTPUT_DIR / "counts"
