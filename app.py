"""
Streamlit chat interface for the National Park trip-planning assistant.

    streamlit run app.py
"""
import os

import streamlit as st

# set_page_config() must be the first Streamlit command in the script, so it
# has to come before anything else touches st (including st.secrets below).
st.set_page_config(page_title="National Park Trip Assistant", page_icon="\U0001F3D4")

# On Streamlit Community Cloud, API keys are set as app secrets rather than
# a .env file - mirror them into the environment so rag.py's
# os.environ[...] lookups work unchanged in both places. Locally/Docker
# there's no secrets.toml at all; depending on Streamlit version that's
# either a FileNotFoundError or an empty st.secrets, so handle both.
try:
    _secrets = dict(st.secrets)
except FileNotFoundError:
    _secrets = {}
for _key in ("NPS_API_KEY", "GROQ_API_KEY"):
    if _key in _secrets:
        os.environ.setdefault(_key, _secrets[_key])

_missing = [k for k in ("NPS_API_KEY", "GROQ_API_KEY") if not os.environ.get(k)]
if _missing:
    st.error(
        f"Missing required environment variable(s): {', '.join(_missing)}. "
        "Copy .env.example to .env and fill them in (or set them as "
        "Streamlit secrets on Community Cloud)."
    )
    st.stop()

import feedback_db
import rag

feedback_db.init_db()

SAMPLE_QUERIES = [
    "What can I do at Zion in the winter?",
    "Is anything closed right now at Yellowstone?",
    "How much does it cost to enter Grand Canyon National Park?",
    "What are the operating hours for Yosemite's visitor centers?",
    "How do I get to Acadia National Park?",
    "Are there any current alerts for Great Smoky Mountains?",
]

with st.sidebar:
    st.header("About this project")
    st.write(
        "**National Park Trip Assistant** is a RAG chat assistant for "
        "planning trips to US National Parks - activities, entrance fees, "
        "hours, directions, and current alerts - grounded in the official "
        "[NPS Open API](https://www.nps.gov/subjects/developer/api-documentation.htm), "
        "not the LLM's general knowledge."
    )
    st.write(
        "Usage and quality signals from this chat (retrieval, prompt "
        "variants, latency, feedback) are tracked on the **monitoring "
        "dashboard** (`dashboard.py`, port 8502)."
    )
    st.subheader("Sample queries to try")
    for q in SAMPLE_QUERIES:
        st.caption(f"- {q}")
    st.caption(
        "Built as the capstone project for "
        "[DataTalksClub's LLM Zoomcamp](https://github.com/DataTalksClub/llm-zoomcamp)."
    )

st.title("National Park Trip Assistant")
st.caption(
    "Ask about activities, entrance fees, hours, directions, or current "
    "alerts for any US National Park. Answers are grounded in the NPS "
    "Open API - not general knowledge."
)

if "history" not in st.session_state:
    st.session_state.history = []

question = st.chat_input("e.g. What can I do at Zion in the winter?")

if question:
    with st.spinner("Looking through park data..."):
        result = rag.answer(question)
    interaction_id = feedback_db.log_interaction(
        question=result["question"],
        answer=result["answer"],
        sources=result["sources"],
        backend=result["backend"],
        variant=result["variant"],
        latency_seconds=result["latency_seconds"],
    )
    st.session_state.history.append({**result, "interaction_id": interaction_id, "feedback": None})

for turn in reversed(st.session_state.history):
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        with st.expander(f"Sources ({len(turn['sources'])})"):
            for source_id in turn["sources"]:
                park_code = turn["source_park_codes"].get(source_id, "")
                if park_code:
                    st.markdown(f"- [{source_id}](https://www.nps.gov/{park_code}/index.htm)")
                else:
                    st.write(f"- {source_id}")

        col1, col2, _ = st.columns([1, 1, 8])
        if col1.button("\U0001F44D", key=f"up-{turn['interaction_id']}"):
            feedback_db.record_feedback(turn["interaction_id"], 1)
            turn["feedback"] = 1
        if col2.button("\U0001F44E", key=f"down-{turn['interaction_id']}"):
            feedback_db.record_feedback(turn["interaction_id"], -1)
            turn["feedback"] = -1
        if turn["feedback"] is not None:
            st.caption("Thanks for the feedback!" if turn["feedback"] == 1 else "Noted, thanks.")
