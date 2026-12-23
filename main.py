from dotenv import load_dotenv

from src.analytics import (
    build_multi_year_financial_df,
    build_risk_register_df,
    plot_revenue_trend,
)
from src.chunk import chunk_documents
from src.config import CHROMA_DIR
from src.embed import build_or_load_vectorstore
from src.generator import build_qa_chain
from src.loader import load_cisco_reports
from src.ml_forecast import train_and_forecast_2026
from src.retriever import inspect_similarity_search


def run_pipeline(force_rebuild_db: bool = False) -> None:
    """Execute the full 5-Year Cisco RAG -> Structured CSV -> FY2026 ML Forecast pipeline."""
    load_dotenv()

    # 1. Ingestion & Vector Indexing
    db_exists = (CHROMA_DIR / "chroma.sqlite3").exists()

    if force_rebuild_db or not db_exists:
        docs = load_cisco_reports()
        chunks = chunk_documents(docs)
        vectorstore = build_or_load_vectorstore(chunks=chunks, force_rebuild=True)
    else:
        vectorstore = build_or_load_vectorstore(force_rebuild=False)

    # 2. Raw Retrieval Check (No LLM)
    inspect_similarity_search(
        vectorstore,
        query="What drove Security revenue growth?",
        k=2,
        fiscal_year=2025,
    )

    # 3. Grounded Q&A Verification
    qa_chain = build_qa_chain(vectorstore, k=6)

    test_questions = [
        "How did Cisco's total revenue change from FY2021 to FY2025?",
        "How much revenue did the Splunk acquisition contribute in FY2024?",
        "What was Cisco's Q1 2027 stock price?",
    ]

    print("\n================ GROUNDED Q&A TESTS ================")

    for q in test_questions:
        print(f"\nQ: {q}")
        print(f"A: {qa_chain.invoke(q)}")

    # 4. Unstructured -> Structured CSV Extraction
    print("\n================ STRUCTURED EXTRACTION ================")

    df_financials = build_multi_year_financial_df(
        vectorstore,
        years=[2021, 2022, 2023, 2024, 2025],
    )

    print("\n--- 5-Year Financial Highlights ---")

    print(
        df_financials[
            [
                "fiscal_year",
                "total_revenue_musd",
                "product_revenue_musd",
                "services_revenue_musd",
            ]
        ].to_string(index=False)
    )

    df_risks = build_risk_register_df(vectorstore, fiscal_year=2025)

    print("\n--- FY2025 Top Risks ---")

    print(
        df_risks[
            ["risk_category", "risk_title", "cited_year_and_page"]
        ].to_string(index=False)
    )

    plot_revenue_trend(df_financials)

    # 5. Machine Learning Forecast for FY2026
    print("\n================ FY2026 ML FORECAST ================")

    forecast_df, metrics = train_and_forecast_2026()

    print("\n--- Actuals + FY2026 Forecast ---")
    print(forecast_df.to_string(index=False))

    print("\nIn-Sample Historical MAE:", metrics)

    print("\nPipeline completed! Run 'python app.py' to launch the interactive chatbot.")


if __name__ == "__main__":
    # Set force_rebuild_db=True the first time you add 2021 & 2022 reports
    run_pipeline(force_rebuild_db=False)