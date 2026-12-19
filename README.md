# Satyameter

Evidence-first AI answer verification built with Streamlit, FAISS, DeBERTa NLI, and TextCNN.

This repository is streamlined for **Streamlit Community Cloud** deployment — unused scripts, offline evaluation files, raw Wikipedia JSON dumps, and training helpers have been removed. The prebuilt vector index (`data/index/`) and TextCNN checkpoint (`models/`) are already included.

## Features

- **4 verification modes**:
  - **Guarded RAG** — Wikipedia-grounded answer checked with DeBERTa NLI.
  - **CNN Verification** — Direct LLM answer checked with TextCNN.
  - **Unguarded baseline** — Direct LLM answer with no retrieval or verification.
  - **Guarded RAG + CNN** — Grounded answer checked with a configurable DeBERTa + TextCNN ensemble.
- **Interactive controls**: quick-try example pills, live threshold sliders (re-score instantly without another model call), claim status filters, visual probability bars, source similarity indicators, and searchable run history with one-click question reload.
- **Midnight Indigo & Cool Slate theme** with Light, Dark, and System mode support (`.streamlit/config.toml`).

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select your repository, branch, and set **Main file path** to:
   ```
   app/streamlit_app.py
   ```
4. Open **Advanced settings → Secrets** and add your Groq API key:
   ```toml
   GROQ_API_KEY = "gsk_your_key_here"
   ```
   Optional overrides supported via Secrets: `GROQ_MODEL`, `GROQ_REASONING_EFFORT`, `LLM_BACKEND`, `EMBED_MODEL`, `NLI_MODEL`, `ENSEMBLE_DEBERTA_WEIGHT`, `ENSEMBLE_TEXTCNN_WEIGHT`, `CPU_THREADS`, `MAX_QUESTION_CHARS`.
5. Click **Deploy**. (Python 3.12 is pinned via `.python-version` and dependencies are pinned in `requirements.txt`.)

## Run Locally

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # Add your GROQ_API_KEY
streamlit run app/streamlit_app.py
```

## Notes & Limits

- Searches a curated, pre-indexed corpus of **59 English Wikipedia articles** (see `data/CORPUS_ATTRIBUTION.md`).
- `NOT FOUND` means insufficient evidence in the current knowledge base — not proof that a claim is false.
- Local SQLite run history (`data/history.sqlite`) is ephemeral on Streamlit Community Cloud and may reset after restarts or redeployments.
