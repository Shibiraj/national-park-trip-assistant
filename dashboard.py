"""
Monitoring dashboard for the assistant: reads every logged interaction and
piece of user feedback from data/feedback.db (written by feedback_db.py / app.py)
and renders usage + quality charts.

    streamlit run dashboard.py --server.port=8502
"""
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

DB_PATH = Path(__file__).parent / "data" / "feedback.db"

st.set_page_config(page_title="Assistant Monitoring", page_icon="\U0001F4CA", layout="wide")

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
        "This page is the **monitoring dashboard**: it charts usage and "
        "quality signals logged from the chat app (`app.py`), not the chat "
        "itself. Ask questions there; come back here to see how retrieval, "
        "prompt variants, latency, and feedback are trending."
    )
    st.caption(
        "Built as the capstone project for "
        "[DataTalksClub's LLM Zoomcamp](https://github.com/DataTalksClub/llm-zoomcamp)."
    )

st.title("National Park Trip Assistant - Monitoring")


@st.cache_data(ttl=30)
def load_interactions():
    if not DB_PATH.exists():
        return pd.DataFrame()
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query("SELECT * FROM interactions", conn)
    if df.empty:
        return df
    df["created_at"] = pd.to_datetime(df["created_at"])
    df["date"] = df["created_at"].dt.date
    return df


df = load_interactions()

if df.empty:
    st.info(
        "No interactions logged yet. Ask the assistant a few questions in "
        "app.py, then refresh this page."
    )
    st.stop()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total questions", len(df))
rated = df["feedback"].notna().sum()
col2.metric("Feedback rate", f"{rated / len(df):.0%}")
up = (df["feedback"] == 1).sum()
down = (df["feedback"] == -1).sum()
col3.metric("Thumbs up / down", f"{up} / {down}")
col4.metric("Avg. latency", f"{df['latency_seconds'].mean():.2f}s")

st.divider()

# Chart 1: question volume over time
st.subheader("Questions per day")
by_day = df.groupby("date").size().rename("questions")
st.bar_chart(by_day)

left, right = st.columns(2)

with left:
    # Chart 2: feedback breakdown
    st.subheader("Feedback breakdown")
    feedback_labels = df["feedback"].map({1: "\U0001F44D up", -1: "\U0001F44E down"}).fillna("no feedback")
    st.bar_chart(feedback_labels.value_counts())

with right:
    # Chart 3: retrieval backend usage
    st.subheader("Retrieval backend usage")
    st.bar_chart(df["backend"].value_counts())

left2, right2 = st.columns(2)

with left2:
    # Chart 4: prompt variant usage
    st.subheader("Prompt variant usage")
    st.bar_chart(df["variant"].value_counts())

with right2:
    # Chart 5: latency distribution
    st.subheader("Latency distribution")
    bins = pd.cut(df["latency_seconds"], bins=10)
    latency_hist = bins.value_counts().sort_index()
    latency_hist.index = latency_hist.index.astype(str)
    st.bar_chart(latency_hist)

# Chart 6: average latency by backend, split by variant
st.subheader("Average latency by backend / variant")
avg_latency = df.groupby(["backend", "variant"])["latency_seconds"].mean().unstack("variant")
st.bar_chart(avg_latency)

st.divider()
st.subheader("Most recent interactions")
st.dataframe(
    df.sort_values("created_at", ascending=False)[
        ["created_at", "question", "backend", "variant", "latency_seconds", "feedback"]
    ].head(50),
    use_container_width=True,
)
