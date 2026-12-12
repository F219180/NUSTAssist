"""All settings in one place. Values come from .env so nothing is hard-coded."""
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

RAW_DIR = ROOT / "data" / "raw"            # PDFs: data/raw/<school>/*.pdf
ROUTING_CSV = ROOT / "data" / "routing" / "routing_table.csv"
INDEX_FILE = ROOT / "storage" / "index.npz"     # vectors, created by ingest.py
CHUNKS_FILE = ROOT / "storage" / "chunks.json"  # chunk text + tags, created by ingest.py
EVAL_CSV = ROOT / "eval" / "test_questions.csv"
RESULTS_DIR = ROOT / "eval" / "results"

SCHOOLS = ["seecs", "s3h"]                 # what a student can pick in the UI
UNIVERSITY = "university"                  # always searched alongside the school
COLLECTION = "nustassist"

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "ollama")
LLM_MODEL = os.getenv("LLM_MODEL", "gemma4:e4b")
# Model used only to rewrite Roman Urdu questions; a smaller one is faster.
REWRITE_MODEL = os.getenv("REWRITE_MODEL", LLM_MODEL)
EMBED_MODEL = os.getenv("EMBED_MODEL", "qwen3-embedding:0.6b")
EMBED_BASE_URL = os.getenv("EMBED_BASE_URL", LLM_BASE_URL)

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 900))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))
TOP_K = int(os.getenv("TOP_K", 5))
MIN_SCORE = float(os.getenv("MIN_SCORE", 0.5))

EMBED_BASE_URL = os.getenv("EMBED_BASE_URL", "http://localhost:11434/v1")
EMBED_API_KEY = os.getenv("EMBED_API_KEY", "ollama")
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "")
MAX_ANSWER_TOKENS = int(os.getenv("MAX_ANSWER_TOKENS", 700))
REWRITE_MODEL = os.getenv("REWRITE_MODEL", LLM_MODEL)
SCHOOL_NAMES = {"seecs": "SEECS (School of Electrical Engineering and Computer Science)",
                "s3h": "S3H (School of Social Sciences and Humanities)"}