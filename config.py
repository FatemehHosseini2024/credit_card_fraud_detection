"""Shared configuration for the fraud-detection reproduction.

Every experiment (run_pipeline, run_sweep, run_paper_exact) imports its
constants from here, so a setting can never drift between scripts.
"""

from pathlib import Path

RANDOM_SEED = 42
TEST_SIZE = 0.25
TARGET_COL = "Class"
SCALE_COLS = ["Time", "Amount"]

# Hybrid strategy (paper sec. 3.3.3): target fraud share of the
# training set in the main pipeline, and the intermediate majority
# level the hybrid resamplers build on.
HYBRID_FRAUD_RATIO = 0.025
MAJORITY_LEVEL = 100_000

# Hybrid ratio sweep (paper sec. 4.4): fraud ratios tried, 1% to 50%.
SWEEP_RATIOS = [0.01, 0.025, 0.05, 0.10, 0.25, 0.50]

ROOT = Path(__file__).resolve().parent
DATASET_URL = "https://zenodo.org/records/7395559/files/creditcard.csv?download=1"
DATASET_PATH = ROOT / "creditcard.csv"

PIPELINE_CSV = ROOT / "pipeline_results.csv"
PIPELINE_PNG = ROOT / "results.png"
SWEEP_CSV = ROOT / "hybrid_sweep_results.csv"
SWEEP_PNG = ROOT / "hybrid_sweep.png"
PAPER_EXACT_CSV = ROOT / "paper_exact_results.csv"
