from typing import Dict, List, Optional, Tuple

from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.config import TOP_K


def get_retriever(
    vectorstore: Chroma,
    k: int = TOP_K,
    fiscal_year: Optional[int] = None,
):
    """Return a LangChain retriever, optionally filtered to a specific fiscal year."""
    search_kwargs: Dict = {"k": k}

    if fiscal_year is not None:
        search_kwargs["filter"] = {"fiscal_year": fiscal_year}

    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs=search_kwargs,
    )


def format_docs(docs: List[Document]) -> str:
    """Format retrieved chunks into a context string with explicit citation headers."""
    formatted_chunks = []

    for i, doc in enumerate(docs, start=1):
        year = doc.metadata.get("fiscal_year", "Unknown")
        page = doc.metadata.get("page", "?")
        source = doc.metadata.get("source_file", "Unknown")

        header = f"[Chunk {i} | Source: {source} | Fiscal Year: {year} | Page: {page}]"

        formatted_chunks.append(f"{header}\n{doc.page_content}")

    return "\n\n---\n\n".join(formatted_chunks)


def inspect_similarity_search(
    vectorstore: Chroma,
    query: str,
    k: int = 3,
    fiscal_year: Optional[int] = None,
) -> List[Tuple[Document, float]]:
    """Run raw similarity search with scores (without an LLM) to verify retrieval."""
    filter_dict = {"fiscal_year": fiscal_year} if fiscal_year else None

    results = vectorstore.similarity_search_with_score(
        query=query,
        k=k,
        filter=filter_dict,
    )

    print(f"\n=== Raw Retrieval Inspection: '{query}' (Year Filter: {fiscal_year}) ===")

    for rank, (doc, score) in enumerate(results, start=1):
        yr = doc.metadata.get("fiscal_year")
        pg = doc.metadata.get("page")
        preview = doc.page_content[:200].replace("\n", " ")

        print(f"#{rank} | Distance: {score:.4f} | FY{yr} Page {pg} -> {preview}...")

    return results