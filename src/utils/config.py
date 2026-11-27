from pathlib import Path


# ============================================================
# Random Seed
# ============================================================

# Shared random seed used across the project.
SEED = 42


# ============================================================
# Project Directory
# ============================================================

# Determine the project root automatically from this file's location.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ============================================================
# Main Directories
# ============================================================

# Directory containing the datasets.
DATA_DIR = PROJECT_ROOT / "data"

# Directory containing the Jupyter notebooks.
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Directory containing saved machine learning models.
MODELS_DIR = PROJECT_ROOT / "models"

# Directory containing generated figures and visualizations.
FIGURES_DIR = PROJECT_ROOT / "figures"

# Directory containing experiment results and evaluation outputs.
RESULTS_DIR = PROJECT_ROOT / "results"

# Directory containing project configuration files.
CONFIGS_DIR = PROJECT_ROOT / "configs"


# ============================================================
# PhysioNet 2019 Dataset Directories
# ============================================================

# Directory containing the original, unmodified datasets.
RAW_DATA_DIR = DATA_DIR / "raw"

# Directory containing patient records from Hospital A.
HOSPITAL_A_DIR = RAW_DATA_DIR / "hospital_A"

# Directory containing patient records from Hospital B.
HOSPITAL_B_DIR = RAW_DATA_DIR / "hospital_B"

PROCESSED_DIR = DATA_DIR / "processed"
GRAPH_TRAINING_SEEDS = (42, 43, 44)
