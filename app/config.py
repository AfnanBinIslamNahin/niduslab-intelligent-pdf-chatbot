
from pathlib import Path
import os

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
EXTRACTED_DIR = DATA_DIR / "extracted"
FIGURES_DIR = DATA_DIR / "figures"
TABLES_DIR = DATA_DIR / "tables"
PROCESSED_DIR = DATA_DIR / "processed"

VECTOR_DB_DIR = BASE_DIR / "vector_db"

PDF_PATH = BASE_DIR / os.getenv(
    "PDF_PATH",
    "data/raw/Machine_Learning_Essentials.pdf"
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

APP_HOST = os.getenv("APP_HOST", "127.0.0.1")
APP_PORT = int(os.getenv("APP_PORT", "8000"))
