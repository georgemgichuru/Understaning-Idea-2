import os
import socket

import pandas as pd
import gradio as gr

from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma


print("Loading tools data...")
df = pd.read_csv("tools_with_scores.csv")
print(f"Loaded {len(df)} tools")

raw_documents = TextLoader("tagged_tool_descriptions.txt", encoding="utf-8").load()
text_splitter = CharacterTextSplitter(
    separator="\n",
    chunk_size=3000,
    chunk_overlap=0,
    is_separator_regex=False,
)
documents = text_splitter.split_documents(raw_documents)
db_tools = Chroma.from_documents(
    documents,
    HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"),
)

TOOL_TYPES = ["All"] + sorted(df["tool_type"].dropna().unique())
COST_OPTIONS = ["All", "Free Only", "Paid Only", "Unknown Only"]
COMPLEXITY = ["All", "Beginner (Low)", "Intermediate (Medium)", "Advanced (High)"]

INVESTIGATION_TYPE_SCORE_MAP = {
    "All": None,
    "CSAM Production / Possession": "csam_relevance",
    "Online Grooming": "grooming_relevance",
    "Dark Web / Hidden Services": "darkweb_relevance",
    "Financial Tracing / Cryptocurrency": "financial_relevance",
    "Social Media / OSINT": "social_media_relevance",
    "Mobile Forensics": "mobile_forensics_relevance",
    "Cross-border Investigation": "cross_border_relevance",
    "Victim Identification": "victim_id_relevance",
    "Trafficking": "trafficking_relevance",
    "Sextortion / Image-based Abuse": "sextortion_relevance",
}

INVESTIGATION_TYPES_LIST = list(INVESTIGATION_TYPE_SCORE_MAP.keys())


def retrieve_tool_recommendations(
    query: str,
    tool_type: str = "All",
    investigation_type: str = "All",
    budget: str = "All",
    complexity: str = "All",
    initial_top_k: int = 30,
    final_top_k: int = 8,
) -> pd.DataFrame:
    def _norm_text(value) -> str:
        return str(value).strip().lower()

    recs = db_tools.similarity_search(query, k=initial_top_k)
    tool_ids_list = [rec.page_content.split()[0] for rec in recs]

    tool_recs = df[df["tool_id"].isin(tool_ids_list)].copy()
    tool_id_order = {tid: i for i, tid in enumerate(tool_ids_list)}
    tool_recs["_rank"] = tool_recs["tool_id"].map(tool_id_order)
    tool_recs = tool_recs.sort_values("_rank").drop(columns=["_rank"])

    if tool_type != "All":
        tool_recs = tool_recs[tool_recs["tool_type"] == tool_type]

    budget_norm = _norm_text(budget)
    cost_norm = tool_recs["cost_tier"].fillna("").map(_norm_text)
    if budget_norm in {"free", "free only"}:
        tool_recs = tool_recs[cost_norm.isin({"free", "free only", "open source", "freemium"})]
    elif budget_norm in {"paid", "paid only"}:
        tool_recs = tool_recs[cost_norm.isin({"paid", "enterprise", "licensed", "commercial"})]
    elif budget_norm in {"unknown", "unknown only"}:
        tool_recs = tool_recs[cost_norm.isin({"unknown", "n/a", "na", ""})]
    elif budget_norm in {"no enterprise", "no enterprise (free/licensed)"}:
        tool_recs = tool_recs[~cost_norm.isin({"enterprise"})]

    if complexity == "Beginner (Low)":
        tool_recs = tool_recs[tool_recs["technical_complexity"] == "Low"]
    elif complexity == "Intermediate (Medium)":
        tool_recs = tool_recs[tool_recs["technical_complexity"].isin(["Low", "Medium"])]

    sort_col = INVESTIGATION_TYPE_SCORE_MAP.get(investigation_type)
    if sort_col and sort_col in tool_recs.columns:
        tool_recs = tool_recs.sort_values(by=sort_col, ascending=False)

    return tool_recs.head(final_top_k)


def build_tool_card(row) -> str:
    desc_words = str(row["description"]).split()
    short_desc = " ".join(desc_words[:40]) + ("..." if len(desc_words) > 40 else "")

    inv_types = row["investigation_types"].replace(";", " · ")
    url = row.get("url", "#")

    return f"""
    <div style="border: 1px solid #2d3748; border-radius: 8px; padding: 12px 14px; margin-bottom: 10px; font-family: 'Inter', sans-serif;">
        <div style="font-size:1rem; font-weight:600; color:#f0f4ff; margin-bottom:4px;">
            <a href="{url}" target="_blank" style="color:#f0f4ff; text-decoration:none;">
                {row['name']}
            </a>
        </div>
        <div style="font-size:0.8rem; color:#a0aec0; margin-bottom:6px;">
            {row['tool_type']} · {row['cost_tier']} · {row['technical_complexity']}
        </div>
        <p style="font-size:0.82rem; color:#a0aec0; line-height:1.5; margin:0 0 6px 0;">
            {short_desc}
        </p>
        <div style="font-size:0.75rem; color:#718096;">
            {inv_types}
        </div>
    </div>
    """


def recommend_tools(query, tool_type, investigation_type, budget, complexity):
    if not query or not query.strip():
        return "<p style='color:#718096; text-align:center; padding:2rem;'>Describe your investigation to get recommendations.</p>"

    results = retrieve_tool_recommendations(
        query=query,
        tool_type=tool_type,
        investigation_type=investigation_type,
        budget=budget,
        complexity=complexity,
    )

    if results.empty:
        return "<p style='color:#f87171; text-align:center; padding:2rem;'>No tools match your filters. Try broadening your criteria.</p>"

    html_parts = [f"<p style='color:#718096; font-size:0.8rem; margin-bottom:12px;'>Showing {len(results)} recommended tools</p>"]
    for _, row in results.iterrows():
        html_parts.append(build_tool_card(row))

    return "".join(html_parts)


CSS = """
body, .gradio-container {
    background: #0d1117 !important;
    font-family: 'Inter', sans-serif;
}
.gr-box, .gr-panel {
    background: #161b22 !important;
    border-color: #21262d !important;
}
h1, h2, h3, p, label { color: #e6edf3 !important; }
"""


def _is_port_available(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def _resolve_server_port(default_port: int = 7860) -> int | None:
    env_port = os.getenv("GRADIO_SERVER_PORT")
    if env_port:
        try:
            port = int(env_port)
        except ValueError as exc:
            raise ValueError("GRADIO_SERVER_PORT must be an integer.") from exc
        if not _is_port_available(port):
            print(
                f"GRADIO_SERVER_PORT {port} is in use; selecting an open port automatically."
            )
            return None
        return port

    if _is_port_available(default_port):
        return default_port

    print(f"Port {default_port} is in use; selecting an open port automatically.")
    return None


with gr.Blocks(title="ICMEC Tool Recommender") as dashboard:
    gr.Markdown(
        """
        # ICMEC Investigative Tool Recommender
        Describe your case in plain English.
        """
    )

    with gr.Row():
        with gr.Column(scale=2):
            query_input = gr.Textbox(
                label="Describe your investigation",
                placeholder=(
                    "e.g. I need to trace cryptocurrency payments used to purchase CSAM "
                    "on a dark web marketplace across multiple countries..."
                ),
                lines=4,
            )

            with gr.Row():
                investigation_type = gr.Dropdown(
                    choices=INVESTIGATION_TYPES_LIST,
                    value="All",
                    label="Investigation type",
                )
                tool_type = gr.Dropdown(
                    choices=TOOL_TYPES,
                    value="All",
                    label="Tool category",
                )

            with gr.Row():
                budget = gr.Dropdown(
                    choices=COST_OPTIONS,
                    value="All",
                    label="Budget",
                )
                complexity = gr.Dropdown(
                    choices=COMPLEXITY,
                    value="All",
                    label="Technical capacity",
                )

            submit_btn = gr.Button("Find tools", variant="primary")

    gr.Markdown("---")
    gr.Markdown("## Recommendations")

    output = gr.HTML(
        value="<p style='color:#4a5568; text-align:center; padding:3rem 0;'>Enter a description above to get started.</p>"
    )

    submit_btn.click(
        fn=recommend_tools,
        inputs=[query_input, tool_type, investigation_type, budget, complexity],
        outputs=output,
    )

    gr.Markdown(
        """
        ---
        Tool data is curated for educational and investigative reference. Always verify
        legal requirements and jurisdictional constraints before use.
        """
    )


if __name__ == "__main__":
    launch_kwargs = {"share": False, "css": CSS}
    server_port = _resolve_server_port()
    if server_port is not None:
        launch_kwargs["server_port"] = server_port
    dashboard.launch(**launch_kwargs)
