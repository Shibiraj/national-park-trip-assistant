# National Park Trip Assistant

A RAG-powered trip planner for U.S. national parks.

This project ingests park and alert data from the NPS API, builds a searchable knowledge base, and answers user questions with grounded responses and citations.

## Included in this repo

- `app.py` — Streamlit user interface
- `rag.py` — retrieval + LLM response generation
- `search.py` — retrieval backend logic
- `data/` — local knowledge base and indexes
- `notebooks/` — exploratory notebooks and analysis
- `certs/` — local certificate files for proxy / TLS setup

## Run locally

1. Copy `.env.example` to `.env` and fill in the required API keys.
2. Install dependencies with `pip install -r requirements.txt`.
3. Launch the app with `streamlit run app.py`.

See the full project documentation in `README.md`.
