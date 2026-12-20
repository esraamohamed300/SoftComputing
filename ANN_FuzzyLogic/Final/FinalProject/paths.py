
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "DataSet"

HEART_CSV = DATA_DIR / "heart.csv"
PREPROCESSOR_JSON = DATA_DIR / "preprocessor.json"
MODEL_JSON = DATA_DIR / "heart_model.json"

RESULTS_DIR = BASE_DIR / "results"
