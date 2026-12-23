import os
from typing import Optional

from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import LLM_MODEL_NAME, LLM_TEMPERATURE, TOP_K
from src.retriever import format_docs, get_retriever
from src.schemas import FiscalHighlight, RiskRegister


def get_llm(
    model_name: str = LLM_MODEL_NAME,
    temperature: float = LLM_TEMPERATURE,
) -> ChatGoogleGenerativeAI:
    """Initialize the Gemini LLM. Requires GOOGLE_API_KEY in .env."""
    if not os.getenv("GOOGLE_API_KEY"):
        raise EnvironmentError(
            "GOOGLE_API_KEY is not set. Create a .env file from .env.example and add your key."
        )

    return ChatGoogleGenerativeAI(model=model_name, temperature=temperature)


def build_qa_chain(
    vectorstore: Chroma,
    k: int = TOP_K,
    fiscal_year: Optional[int] = None,
):
    """Build a strict, citation-backed LCEL RAG chain for grounded Q&A."""
    llm = get_llm()
    retriever = get_retriever(vectorstore, k=k, fiscal_year=fiscal_year)

    system_prompt = (
        "You are a financial analyst assistant specializing in Cisco Systems' annual reports.\n"
        "Answer the user's question using ONLY the provided context chunks.\n"
        "Rules:\n"
        "1. Every factual claim must cite the Fiscal Year and Page number (e.g., [FY2024, Page 42]).\n"
        "2. Do not mix up figures across different fiscal years.\n"
        "3. If the answer cannot be found in the provided context, reply exactly with: "
        "'I cannot find this information in the provided Cisco annual reports.'\n\n"
        "Context:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{question}"),
        ]
    )

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain


def extract_fiscal_highlight(vectorstore: Chroma, fiscal_year: int) -> FiscalHighlight:
    """Retrieve financial & strategic context for a fiscal year into a FiscalHighlight object."""
    llm = get_llm()
    structured_llm = llm.with_structured_output(FiscalHighlight)

    retriever = get_retriever(vectorstore, k=8, fiscal_year=fiscal_year)

    query = (
        f"Cisco fiscal year {fiscal_year} total revenue product revenue services revenue "
        "operating income net income growth drivers AI strategy acquisition"
    )

    docs = retriever.invoke(query)
    context = format_docs(docs)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a financial data extraction engine. Extract the requested fields "
                "strictly from the FY{fiscal_year} Cisco Annual Report context below. "
                "Return all dollar figures in millions of USD as floats (e.g., 56998.0).\n\n"
                "Context:\n{context}",
            ),
            (
                "human",
                "Extract the structured FiscalHighlight summary for Fiscal Year {fiscal_year}.",
            ),
        ]
    )

    return (prompt | structured_llm).invoke({"fiscal_year": fiscal_year, "context": context})


def extract_risk_register(vectorstore: Chroma, fiscal_year: int = 2025) -> RiskRegister:
    """Retrieve Item 1A Risk Factors and extract top 5 risks into a RiskRegister object."""
    llm = get_llm()
    structured_llm = llm.with_structured_output(RiskRegister)

    retriever = get_retriever(vectorstore, k=8, fiscal_year=fiscal_year)

    query = (
        f"Item 1A Risk Factors cybersecurity supply chain artificial intelligence "
        f"macroeconomic competition acquisition integration risks FY{fiscal_year}"
    )

    docs = retriever.invoke(query)
    context = format_docs(docs)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an enterprise risk analyst. Extract the top 5 distinct business risks "
                "from the provided Cisco Annual Report context. Include accurate fiscal year and "
                "page citations from the chunk headers.\n\nContext:\n{context}",
            ),
            (
                "human",
                "Extract 5 structured RiskItem entries for FY{fiscal_year}.",
            ),
        ]
    )

    return (prompt | structured_llm).invoke({"fiscal_year": fiscal_year, "context": context})