from pathlib import Path
from typing import List, Optional

import torch
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL_NAME


def get_device() -> str:
    """Detect best available local compute device (CUDA, Apple MPS, or CPU)."""
    if torch.cuda.is_available():
        return "cuda"

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"

    return "cpu"


def get_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> HuggingFaceEmbeddings:
    """Initialize the local HuggingFace embedding model."""
    device = get_device()

    print(f"Initializing embedding model '{model_name}' on device: {device}")

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_or_load_vectorstore(
    chunks: Optional[List[Document]] = None,
    persist_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    force_rebuild: bool = False,
) -> Chroma:
    """Create a new ChromaDB vector store or load an existing persisted DB."""
    embeddings = get_embedding_model()
    db_exists = (persist_dir / "chroma.sqlite3").exists()

    if db_exists and not force_rebuild:
        print(f"Loading existing ChromaDB from {persist_dir}...")

        vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=str(persist_dir),
        )

        print(f"Loaded vector store with {vectorstore._collection.count()} indexed chunks.")

        return vectorstore

    if not chunks:
        raise ValueError("Cannot build a new vector store without input chunks.")

    print(f"Indexing {len(chunks)} chunks into ChromaDB at {persist_dir}...")

    batch_size = 250

    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectorstore.add_documents(batch)

        print(f"  Indexed {min(start + batch_size, len(chunks))}/{len(chunks)} chunks...")

    print("Vector store indexing complete!")

    return vectorstore