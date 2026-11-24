"""Paths, seed and constants."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Data folder: data/ by default, or set SHOW_CLUSTERS_DATA to another folder
DATA_DIR = Path(os.environ.get("SHOW_CLUSTERS_DATA", ROOT / "data"))
USER_SHOWS_TXT = DATA_DIR / "user-shows.txt"
SHOWS_TXT = DATA_DIR / "shows.txt"
OUTPUT_DIR = ROOT / "outputs"

SEED = 0
K_RANGE = range(2, 16)
N_RESAMPLES = 20        # random user subsets for the stability check
KEEP = 0.8              # share of users kept in each subset
N_SHUFFLES = 1000       # shuffled-label baselines
CHOSEN_K = 9
SECOND_BEST_K = 10
