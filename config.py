"""Central place for file paths and settings, so every module agrees."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

try:  # read settings (LLM_PROVIDER, GEMINI_API_KEY, ...) from the .env file if python-dotenv is installed
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# ML part: real NIJ Recidivism Challenge training data
NIJ_CSV = DATA_DIR / "NIJ_DataSet.csv"

# Research-assistant part: entity test cases (can be overridden with the ENTITY_CSV env variable)
ENTITY_CSV = Path(os.getenv("ENTITY_CSV", DATA_DIR / "entity_matching_test_cases.csv"))

MODEL_FILE = OUTPUT_DIR / "risk_model.joblib"
LOG_FILE = OUTPUT_DIR / "research.log"

# Which LLM writes the AI analysis: "ollama" (local Llama, default) or "gemini" (cloud, needs API key)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()

# Ollama (local). Leave OLLAMA_MODEL empty to auto-pick an installed Llama model.
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "").strip()

# Gemini model name lives here so it can be changed without editing code
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")

RANDOM_STATE = 42
