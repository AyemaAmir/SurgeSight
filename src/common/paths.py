"""Where the data lives. The same code runs on a laptop and on Colab, so no path is written anywhere else."""

import os
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]
COLAB_DATA = Path("/content/drive/MyDrive/SurgeSight_Data")


def find_data_root():
    """SURGESIGHT_DATA if it is set, else the folder next to the repository, else Google Drive on Colab."""
    if os.environ.get("SURGESIGHT_DATA"):
        return Path(os.environ["SURGESIGHT_DATA"]).expanduser()
    beside_repo = REPO_DIR.parent / "SurgeSight_Data"
    return COLAB_DATA if COLAB_DATA.exists() and not beside_repo.exists() else beside_repo


DATA_ROOT = find_data_root()

# Written by Module 1 (read only here)
PROCESSED = DATA_ROOT / "02_Processed_Hospital_Data" / "hospital_capacity"
CLEANED = DATA_ROOT / "03_Cleaned_Hospital_Data" / "hospital_capacity_cleaned"
MODEL_READY = DATA_ROOT / "04_Model_Ready_Hospital_Data" / "hospital_model_ready"
SAMPLE = DATA_ROOT / "04_Model_Ready_Hospital_Data" / "sample_10pct"

# Written by Module 2
MODEL_OUTPUTS = DATA_ROOT / "07_Model_Outputs"       # features, predictions, saved models
SERVING = DATA_ROOT / "08_Serving_Layer"             # small files for the app
REPORTS = REPO_DIR / "docs" / "reports"              # small result tables, kept in Git
FIGURES = REPO_DIR / "docs" / "figures"
