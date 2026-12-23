import os
from pathlib import Path

# Resolves to the cisco_rag/ project root automatically
BASE_DIR = Path(
    os.getenv("CISCO_RAG_BASE_DIR", Path(__file__).resolve().parent.parent)
)

DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
OUTPUT_DIR = BASE_DIR / "outputs"

CHROMA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact filenames for all 5 Cisco Annual Reports
PDF_YEAR_MAP = {
    "cisco-annual-report-2021.pdf": 2021,
    "cisco-annual-report-2022.pdf": 2022,
    "cisco-annual-report-2023.pdf": 2023,
    "2024-cisco-full-annual-report.pdf": 2024,
    "2025-cisco-full-annual-report.pdf": 2025,
}

# Chunking hyperparameters
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# Local embedding model & ChromaDB settings
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "cisco_annual_reports_5yr"

# LLM settings
LLM_MODEL_NAME = "gemini-3.5-flash-lite"

LLM_TEMPERATURE = 0.0

# Retrieval settings
TOP_K = 5