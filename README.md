# ICMEC Investigative Tool Recommender

## Install dependencies

```bash
pip install pandas numpy transformers torch tqdm gradio
pip install langchain langchain-community langchain-huggingface langchain-chroma
pip install sentence-transformers chromadb
```

## Running

Run the notebooks in order first, then launch the dashboard.

```bash
# 1. Open Jupyter and run these in order:
#    data_exploration.ipynb   →  generates tools.csv
#    tool_scoring.ipynb       →  generates tools_with_scores.csv
#    vector_search.ipynb      →  generates tagged_tool_descriptions.txt

# 2. Launch the dashboard
python dashboard.py
```

App runs at `http://127.0.0.1:7860`