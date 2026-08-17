# National Park Trip Assistant

A RAG-powered chat assistant for planning trips to US National Parks. Ask
about activities, entrance fees, operating hours, directions, or current
alerts for any park unit, and get answers grounded in the official
[NPS Open API](https://www.nps.gov/subjects/developer/api-documentation.htm)
— not the LLM's general knowledge.

Built as the capstone project for
[DataTalksClub's LLM Zoomcamp](https://github.com/DataTalksClub/llm-zoomcamp),

## Problem description

Planning a National Park trip means digging through a sprawling set of NPS
web pages per park — fees, hours, "things to do", and alerts for closures or
hazards all live in different places, and it's easy to miss something (e.g.
plan a hike around a trail that's currently closed). There's no single place
to just ask "what can I do at Zion in the winter, and is anything closed
right now?" and get a grounded answer.

This assistant solves that by ingesting the NPS Open API (park profiles,
things-to-do write-ups, and live alerts) into a searchable knowledge base,
then answering natural-language questions over it with an LLM, always citing
which documents the answer came from. Because retrieval is scoped to the
ingested NPS data, the assistant says so instead of guessing when it
doesn't have the answer.

## Architecture

```
NPS Open API  --ingest.py (dlt pipeline)-->  data/nps.duckdb
                                                    |
                                             build_index.py
                                                    |
                          data/documents.json + text_index.pkl
                                    + vector_index.pkl
                                                    |
                                    search.py (retrieval: text, vector,
                                        or hybrid RRF of both)
                                                    |
                                        rag.py  (prompt + Groq LLM call)
                                                    |
                              app.py (Streamlit chat UI + feedback)
                                                    |
                          feedback_db.py (SQLite: interactions + thumbs up/down)
                                                    |
                              dashboard.py (Streamlit monitoring dashboard)
```

- **Ingestion** (`ingest.py`) — an automated [dlt](https://dlthub.com/)
  pipeline that pulls every park unit, "things to do" entry, and active
  alert from the NPS API and loads them as tables in a local DuckDB database
  (`data/nps.duckdb`).
- **Indexing** (`build_index.py`) — reads those tables, flattens them into
  short, retrievable documents (`data/documents.json`), and builds two
  indexes: a keyword/TF-IDF index and a sentence-embedding vector index
  (both via [minsearch](https://github.com/alexeygrigorev/minsearch)).
- **Retrieval** (`search.py`) — a thin wrapper so the rest of the app doesn't
  care which backend is in use: `text` (TF-IDF), `vector` (embeddings), or
  `hybrid` (Reciprocal Rank Fusion of both — see
  [Best practices](#best-practices) below).
- **Generation** (`rag.py`) — retrieves context, fills a prompt template, and
  calls Groq (`openai/gpt-oss-120b`) to produce the answer.
- **Evaluation** (`eval_ground_truth.py`, `eval_retrieval.py`, `eval_rag.py`)
  — generates ground truth questions per document, then compares retrieval
  backends (Hit Rate / MRR) and prompt variants (LLM-as-judge relevance /
  groundedness) to pick the defaults used above.
- **UI + monitoring** (`app.py`, `feedback_db.py`, `dashboard.py`) — a
  Streamlit chat interface that logs every question, answer, and 👍/👎
  feedback to a local SQLite database, plus a separate Streamlit dashboard
  that charts that log.

## Tech stack

- **Ingestion**: [dlt](https://dlthub.com/) (automated pipeline) into
  [DuckDB](https://duckdb.org/)
- **Retrieval**: [minsearch](https://github.com/alexeygrigorev/minsearch)
  (TF-IDF text index + sentence-embedding vector index) with a hybrid RRF
  layer on top
- **Embeddings**: `sentence-transformers` (`all-MiniLM-L6-v2`)
- **LLM**: [Groq](https://console.groq.com/) (`openai/gpt-oss-120b` for
  answers and judging, `openai/gpt-oss-20b` for ground-truth generation)
- **UI**: [Streamlit](https://streamlit.io/)
- **Monitoring**: SQLite (`data/feedback.db`) + a Streamlit dashboard
- **Data source**: [NPS Open API](https://www.nps.gov/subjects/developer/get-started.htm)
- **Deployment**: Docker / docker-compose, and Streamlit Community Cloud

## Setup

### 1. Get your API keys

- A free [NPS API key](https://www.nps.gov/subjects/developer/get-started.htm)
- A free [Groq API key](https://console.groq.com/keys)

```bash
cp .env.example .env
# then fill in NPS_API_KEY and GROQ_API_KEY
```

(`.streamlit/secrets.toml.example` is the equivalent for Streamlit Community
Cloud, where you paste the filled-in values into the app's Settings →
Secrets instead of using a `.env` file — see
[Streamlit Community Cloud](#streamlit-community-cloud) below. You don't
need to create a real `secrets.toml` for Docker or local runs — `.env` is
enough. The Docker image ships an empty `secrets.toml` so Streamlit doesn't
log a `No secrets found` notice there; `app.py` checks `.env` itself and
shows a clear error if `NPS_API_KEY`/`GROQ_API_KEY` are actually missing —
see [Troubleshooting](#troubleshooting).)

### 2. Run the app

Pick one:

#### Option A: Docker

```bash
docker compose up --build
```

This builds the image and starts both services against the knowledge base
already committed under `data/` (`documents.json`, `text_index.pkl`,
`vector_index.pkl`) — no separate ingest/build step needed. The app is
served at http://localhost:8501, the dashboard at http://localhost:8502.

The `app` service mounts your host's `~/.cache/huggingface` into the
container (read-only) and sets `HF_HUB_OFFLINE=1`, so the vector search
model runs from that local cache instead of contacting `huggingface.co` at
startup — see [Troubleshooting](#troubleshooting) if you haven't run this
project locally before and that cache doesn't exist yet.

if applicable drop your proxy's root CA into `certs/` before building the project.

#### Option B: Install dependencies manually

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python ingest.py        # dlt pipeline: NPS API -> data/nps.duckdb
python build_index.py   # data/nps.duckdb -> documents.json, text_index.pkl, vector_index.pkl

streamlit run app.py
```

And, in a second terminal, the monitoring dashboard:

```bash
streamlit run dashboard.py --server.port=8502
```

Requires Python 3.11+.

### 3. (Optional) Run the evaluation pipeline

```bash
python eval_ground_truth.py   # generates data/ground_truth.csv
python eval_retrieval.py      # compares text vs. vector vs. hybrid retrieval (Hit Rate / MRR)
python eval_rag.py            # compares prompt variants (LLM-as-judge)
```

The winning backend/prompt from these runs are hardcoded as the defaults in
`rag.py` (`RETRIEVAL_BACKEND`) and `prompts.py` (`DEFAULT_VARIANT`) — rerun
and update them if you regenerate the ground truth or change the corpus.
Requires dependencies installed per Option B above (the eval scripts aren't
containerized).

## Retrieval evaluation

`eval_retrieval.py` scores the `text` (TF-IDF), `vector` (embedding), and
`hybrid` (RRF fusion of both) backends at k=5 using Hit Rate and Mean
Reciprocal Rank against the generated ground truth, and prints the winner.
The result is wired into `search.py` / `rag.py` as `RETRIEVAL_BACKEND`.

## RAG evaluation

`eval_rag.py` runs both prompt variants from `prompts.py`
(`baseline` vs. `grounded`) over a sample of ground-truth questions and uses
an LLM judge (Groq) to score relevance and groundedness (1–5) for each. The
better-scoring variant is set as `prompts.DEFAULT_VARIANT`.

## Best practices

- **Hybrid search** (`search.search_hybrid` in `search.py`) — fuses the
  `text` and `vector` rankings with Reciprocal Rank Fusion instead of
  trusting either backend alone, and is evaluated head-to-head against both
  in `eval_retrieval.py`. On this corpus, plain `vector` search still wins
  on MRR (fusing in the much weaker text ranking dilutes it), so `hybrid`
  isn't the default — but it's implemented and evaluated, and is one line
  away (`RETRIEVAL_BACKEND = "hybrid"` in `rag.py`) if the corpus changes.

## Monitoring

Every question/answer pair is logged to `data/feedback.db` (SQLite) via
`feedback_db.py`, including the retrieval backend, prompt variant, latency,
and any 👍/👎 feedback collected from the Streamlit UI. `dashboard.py` reads
that log and renders:

1. Questions per day
2. Feedback breakdown (👍 / 👎 / no feedback)
3. Retrieval backend usage
4. Prompt variant usage
5. Latency distribution
6. Average latency by backend/variant
7. A table of the most recent interactions

Run it with `streamlit run dashboard.py --server.port=8502` (or via
`docker compose up`, which starts it alongside the main app).

## Deployment

### Docker / docker-compose

See [Setup](#setup) above (Option A). `docker-compose.yml` defines two
services from the same image: `app` (port 8501) and `dashboard` (port 8502),
both mounting `./data` (which includes `feedback.db`) from the host so they
share the same knowledge base and log.

### Streamlit Community Cloud

The app is also deployable for free on
[Streamlit Community Cloud](https://streamlit.io/cloud):

1. Push this repo to GitHub (the prebuilt `data/documents.json`,
   `data/text_index.pkl`, and `data/vector_index.pkl` are committed on
   purpose — Community Cloud only runs `pip install -r requirements.txt`,
   not `ingest.py`/`build_index.py`, so the deployed app needs them ready to
   load).
2. Go to [share.streamlit.io](https://share.streamlit.io), connect the repo,
   and set the main file to `app.py`.
3. In the app's **Settings → Secrets**, paste the contents of
   `.streamlit/secrets.toml.example` with real values:
   ```toml
   NPS_API_KEY = "..."
   GROQ_API_KEY = "..."
   ```
   (`app.py` mirrors these into `os.environ` at startup, so the rest of the
   code doesn't need to know about `st.secrets`.)
4. Deploy. If you also want the monitoring dashboard hosted, repeat the
   process as a second app pointed at `dashboard.py` — note it reads
   `data/feedback.db`, which on Community Cloud is ephemeral per-container
   storage, not a shared volume, so `app`'s and `dashboard`'s logs won't be
   the same one unless deployed together some other way (e.g. both in one
   container, or pointed at a hosted SQLite/Postgres instead).

## Troubleshooting

- **`groq.APIConnectionError: Connection error.` (or a raw
  `CERTIFICATE_VERIFY_FAILED` calling `api.groq.com`) on `docker compose
  up`** — same root cause as the Hugging Face SSL issue below (a corporate
  TLS-intercepting proxy), but this call can't be avoided by caching since
  it's a live LLM request. The generic-looking `Connection error.` message
  is what `groq`'s client raises when the underlying TLS handshake fails,
  including a missing/untrusted proxy CA cert (e.g. Zscaler) — it doesn't
  always surface the underlying SSL error directly. Drop your proxy's root
  CA cert into `certs/` (see `certs/README.md`) before `docker compose up
  --build`; the Dockerfile merges it into the image's CA bundle
  automatically (`SSL_CERT_FILE`) and is a no-op if `certs/` is empty.
  Nothing in `certs/` is committed to git.

- **`groq.NotFoundError: model_not_found` (404)** — Groq's available model
  catalog changes over time; a model name hardcoded in `rag.py`
  (`ANSWER_MODEL`), `eval_rag.py` (`JUDGE_MODEL`), or `eval_ground_truth.py`
  (`GEN_MODEL`) may no longer exist on your account. Run
  `client.models.list()` (see the [Groq docs](https://console.groq.com/docs/models))
  to see what's currently available and update the constant.

- **`requests.exceptions.SSLError` / `CERTIFICATE_VERIFY_FAILED` fetching
  `huggingface.co` on `docker compose up`** — the `vector`/`hybrid` search
  backends load a `sentence-transformers` embedding model, which checks
  `huggingface.co` for updates even when a local copy is cached. On a
  corporate network with a TLS-intercepting proxy (e.g. Zscaler), the
  container's trust store doesn't have that proxy's certificate, so this
  network call fails. Fixed in `docker-compose.yml` by mounting your host's
  `~/.cache/huggingface` (already populated the first time you ran
  `ingest.py`/`build_index.py` or the app locally) into the container
  read-only and setting `HF_HUB_OFFLINE=1`, so it reads the cached model
  instead of calling out. If you hit this and have never run the project
  outside Docker, run `python build_index.py` locally once (Option B, step
  by step) to populate that cache, then retry `docker compose up`.

- **`StreamlitSetPageConfigMustBeFirstCommandError` on `docker compose up`** —
  fixed: `app.py` now calls `st.set_page_config()` before touching
  `st.secrets`. On Docker/local there's no `.streamlit/secrets.toml`, and on
  some Streamlit versions merely *accessing* `st.secrets` in that case
  renders a "No secrets found" notice as the first element on the page,
  which then blocks `set_page_config()` from being the first command.

- **`No secrets found` notice on `docker compose up`** — this is Streamlit
  logging that it found no `secrets.toml`, which is expected for Docker/
  local runs (they use `.env` instead) but confusing to see on every
  startup. The Dockerfile now creates an empty `.streamlit/secrets.toml` in
  the image so Streamlit finds a valid file and stays quiet. `app.py`
  separately checks `os.environ` for `NPS_API_KEY`/`GROQ_API_KEY` after
  loading `.env`/secrets and shows `st.error(...)` with the actual missing
  key(s) if either is genuinely unset — that's the error you should expect
  to see instead if setup is actually incomplete.

- **`sqlite3.OperationalError: unable to open database file` on
  `docker compose up`** — fixed: `feedback.db` now lives at
  `data/feedback.db`, inside the directory that's already bind-mounted as a
  whole. Previously it was bind-mounted individually
  (`./feedback.db:/app/feedback.db`); since it's gitignored, a fresh clone
  has no `feedback.db` on the host, and Docker's bind mount silently creates
  a *directory* at a missing single-file source path instead of a file —
  sqlite then fails to open a directory as a database. If you hit this on an
  older checkout, delete the directory Docker created (`rm -rf feedback.db`
  at the repo root, if present) and pull the latest `docker-compose.yml`.

## Project structure

```
.
├── app.py                    # Streamlit chat UI
├── dashboard.py               # Streamlit monitoring dashboard
├── ingest.py                    # dlt pipeline: NPS API -> data/nps.duckdb
├── build_index.py                # data/nps.duckdb -> documents.json + search indexes
├── search.py                      # retrieval backend wrapper (text / vector / hybrid)
├── rag.py                          # retrieve -> prompt -> Groq -> answer
├── prompts.py                      # prompt variants for the answer step
├── feedback_db.py                   # SQLite interaction/feedback log
├── eval_ground_truth.py              # generates ground truth Q&A pairs
├── eval_retrieval.py                  # retrieval backend comparison
├── eval_rag.py                         # prompt variant comparison (LLM judge)
├── data/
│   ├── nps.duckdb                      # raw NPS API data (generated, gitignored)
│   ├── documents.json                   # flattened documents (committed, for deployment)
│   ├── text_index.pkl                    # TF-IDF index (committed, for deployment)
│   ├── vector_index.pkl                   # embedding index (committed, for deployment)
│   ├── ground_truth.csv                    # eval Q&A pairs (committed, for reproducibility)
│   └── feedback.db                          # interaction/feedback log (generated, gitignored)
├── .streamlit/secrets.toml.example         # template for Streamlit Cloud secrets
├── certs/                                   # optional (gitignored)
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```
