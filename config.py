"""Central place for file paths and settings, so every module agrees."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# ML part: real NIJ Recidivism Challenge training data
NIJ_CSV = DATA_DIR / "NIJ_DataSet.csv"

# Research-assistant part: entity test cases (can be overridden with the ENTITY_CSV env variable)
ENTITY_CSV = Path(os.getenv("ENTITY_CSV", DATA_DIR / "entity_matching_test_cases.csv"))

MODEL_FILE = OUTPUT_DIR / "risk_model.joblib"
LOG_FILE = OUTPUT_DIR / "research.log"

# Gemini model name lives here so it can be changed without editing code
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")

RANDOM_STATE = 42
