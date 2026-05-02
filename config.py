# config.py
"""
Main configuration file
----------------------
Contains all static project settings
"""

import os
import sys
from pathlib import Path


def _configure_stdio_utf8():
    """Avoid UnicodeEncodeError on Windows consoles with legacy encodings."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError, AttributeError):
                pass


_configure_stdio_utf8()

# Directories
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / 'data'
MODELS_DIR = BASE_DIR / 'models'
RESULTS_DIR = BASE_DIR / 'results'

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, RESULTS_DIR]:
    directory.mkdir(exist_ok=True)

# NBA API settings
NBA_API_DELAY = 0.6  # seconds between requests
NBA_API_MAX_RETRIES = 3

# Required seasons
SEASONS = [
    '2018-19', '2019-20', '2020-21', 
    '2021-22', '2022-23', '2023-24', '2024-25', '2025-26'
]

# Model settings
ROLLING_WINDOWS = [3, 5, 10, 15]  # rolling average windows
ELO_K_FACTOR = 20  # Elo update factor
ELO_INITIAL = 1500  # Initial Elo rating
HOME_COURT_ADVANTAGE = 100  # Home court advantage (Elo points)

# Training settings
TRAIN_TEST_SPLIT = 0.8  # 80% training, 20% testing
CV_FOLDS = 5  # Number of cross-validation folds

# Features (Features) used
BASIC_FEATURES = [
    'DAYS_REST_HOME', 'DAYS_REST_AWAY',
    'BACK_TO_BACK_HOME', 'BACK_TO_BACK_AWAY',
    'ELO_HOME', 'ELO_AWAY', 'ELO_DIFF',
    'HOME_COURT',
    # New psychological and injury features
    'MOMENTUM_HOME', 'MOMENTUM_AWAY',
    'PSYCHOLOGY_HOME', 'PSYCHOLOGY_AWAY',
    'INJURY_IMPACT_HOME', 'INJURY_IMPACT_AWAY',
    'LINEUP_STABILITY_HOME', 'LINEUP_STABILITY_AWAY'
]

# FIXED: Removed columns that do not exist in raw_games.csv (OREB, DREB, STL, BLK)
ROLLING_FEATURES = [
    'PTS', 'FG_PCT', 'FG3_PCT', 'FT_PCT',
    'REB', 'AST', 'TOV', 'PLUS_MINUS'
]

