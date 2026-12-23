import re
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from src.config import DATA_DIR, PDF_YEAR_MAP


def clean_text(text: str) -> str:
    """
    Strip PDF extraction noise from annual reports:
    - Unicode replacement characters
    - Long dot-leaders in financial tables (e.g., 'Total revenue ...... 56,998')
    - Excessive whitespace and blank lines
    """
    if not text:
        return ""

    text = text.replace("\ufffd", " ")
    text = re.sub(r"[._]{3,}", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def load_cisco_reports(data_dir: Path = DATA_DIR) -> List[Document]:
    """
    Load all 5 Cisco Annual Report PDFs, clean their text,
    and enrich each page Document with fiscal_year and 1-indexed page metadata.
    """
    all_docs: List[Document] = []

    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    for filename, fiscal_year in PDF_YEAR_MAP.items():
        pdf_path = data_dir / filename

        if not pdf_path.exists():
            print(f"[WARNING] Missing expected file: {pdf_path}. Skipping.")
            continue

        print(f"Loading {filename} (FY{fiscal_year})...")
        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()

        kept_pages = 0

        for doc in pages:
            cleaned = clean_text(doc.page_content)

            if len(cleaned) < 50:
                continue

            doc.page_content = cleaned
            raw_page = doc.metadata.get("page", 0)
            doc.metadata["page"] = int(raw_page) + 1
            doc.metadata["fiscal_year"] = fiscal_year
            doc.metadata["source_file"] = filename

            all_docs.append(doc)
            kept_pages += 1

        print(f"  -> Loaded {kept_pages} non-empty pages for FY{fiscal_year}.")

    if not all_docs:
        raise RuntimeError(f"No PDF documents loaded from {data_dir}. Check your data/ folder.")

    print(f"\nTotal cleaned pages loaded across all reports: {len(all_docs)}")

    return all_docs