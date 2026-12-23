import gradio as gr
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.config import OUTPUT_DIR
from src.embed import build_or_load_vectorstore
from src.generator import get_llm
from src.ml_forecast import train_and_forecast_2026
from src.retriever import format_docs, get_retriever


load_dotenv()

vectorstore = build_or_load_vectorstore(force_rebuild=False)
llm = get_llm()

CHAT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a Cisco Systems financial analyst assistant.\n"
            "Answer ONLY using the retrieved context below and conversation history.\n"
            "Cite every factual claim with [FY202X, Page Y].\n"
            "If the answer is not in the context, reply: "
            "'I cannot find this information in the provided Cisco annual reports.'\n\n"
            "Conversation History:\n{history}\n\n"
            "Retrieved Context:\n{context}",
        ),
        ("human", "{question}"),
    ]
)


def _format_history(history) -> str:
    """Safely format Gradio chat history (tuples or message dicts) into plain text."""
    if not history:
        return "None"

    lines = []

    for turn in history[-4:]:
        if isinstance(turn, dict):
            role = turn.get("role", "user").capitalize()
            content = turn.get("content", "")
            lines.append(f"{role}: {content}")

        elif isinstance(turn, (list, tuple)) and len(turn) == 2:
            lines.append(f"User: {turn[0]}\nAssistant: {turn[1]}")

    return "\n".join(lines) if lines else "None"


def chat_with_cisco(message, history, year_filter, top_k):
    fy = None if year_filter == "All Years" else int(year_filter.replace("FY", ""))

    retriever = get_retriever(vectorstore, k=int(top_k), fiscal_year=fy)

    docs = retriever.invoke(message)
    context_str = format_docs(docs)

    chain = CHAT_PROMPT | llm | StrOutputParser()

    answer = chain.invoke(
        {
            "history": _format_history(history),
            "context": context_str,
            "question": message,
        }
    )

    evidence = "\n".join(
        f"- **FY{d.metadata.get('fiscal_year')} | Page {d.metadata.get('page')}** — "
        f"{d.page_content[:140].replace(chr(10), ' ')}..."
        for d in docs
    )

    return f"{answer}\n\n---\n**Retrieved Evidence:**\n{evidence}"


def run_forecast_tab():
    forecast_df, metrics = train_and_forecast_2026()

    chart_path = str(OUTPUT_DIR / "cisco_2026_forecast.png")

    return forecast_df, chart_path, f"Historical Fit MAE ($M): {metrics}"


with gr.Blocks(title="Cisco 5-Year RAG & FY2026 Forecast") as demo:
    gr.Markdown("# Cisco Annual Reports (FY2021–FY2025) RAG & ML Assistant")

    with gr.Tab("Interactive RAG Chatbot"):
        gr.ChatInterface(
            fn=chat_with_cisco,
            additional_inputs=[
                gr.Dropdown(
                    ["All Years", "FY2021", "FY2022", "FY2023", "FY2024", "FY2025"],
                    value="All Years",
                    label="Fiscal Year Filter",
                ),
                gr.Slider(2, 10, value=5, step=1, label="Top-K Chunks"),
            ],
            examples=[
                ["How did Cisco's total revenue evolve from FY2021 to FY2025?", "All Years", 6],
                ["What supply-chain challenges were highlighted in FY2022?", "FY2022", 5],
                ["How much revenue did Splunk contribute in FY2024?", "FY2024", 5],
                ["What are Cisco's top AI and cybersecurity risks?", "FY2025", 5],
                ["What was Cisco's Q1 2027 stock price?", "All Years", 5],
            ],
        )

    with gr.Tab("FY2026 ML Forecast (From RAG CSV)"):
        gr.Markdown(
            "Generates a Ridge Regression forecast for FY2026 using the 5-year CSV extracted by RAG."
        )

        run_btn = gr.Button("Run FY2026 Forecast", variant="primary")
        metrics_out = gr.Textbox(label="Model Fit Summary")
        df_out = gr.Dataframe(label="Historical Actuals & FY2026 Forecast ($ Millions USD)")
        img_out = gr.Image(label="Revenue Trend & FY2026 Prediction")

        run_btn.click(
            fn=run_forecast_tab,
            outputs=[df_out, img_out, metrics_out],
        )


if __name__ == "__main__":
    demo.launch(server_port=7860)