"""
Turns the NPS data loaded by ingest.py's dlt pipeline (data/nps.duckdb) into
a flat list of short, retrievable documents (data/documents.json), and
builds/saves both search indexes used by the retrieval comparison in
eval_retrieval.py:

- a minsearch.Index (TF-IDF over text fields)
- a minsearch.VectorSearch index (sentence-transformer embeddings)

Run after ingest.py:

    python build_index.py
"""
import json
from pathlib import Path

import duckdb
import numpy as np
from minsearch import Index, VectorSearch
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(__file__).parent / "data"
DB_PATH = DATA_DIR / "nps.duckdb"
DATASET = "nps_data"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def _json(value):
    return json.loads(value) if value else []


def _activity_names(activities):
    return ", ".join(a.get("name", "") for a in activities or [] if a.get("name"))


def build_park_documents(parks):
    docs = []
    for park in parks:
        code = park.get("park_code", "")
        name = park.get("full_name", "")
        designation = park.get("designation", "")
        states = park.get("states", "")
        activities = _activity_names(_json(park.get("activities")))
        description = park.get("description", "")

        overview = (
            f"{name} ({designation}) is located in {states}. {description} "
            f"Activities available: {activities}."
        )
        docs.append({
            "id": f"park-{code}-overview",
            "park_code": code,
            "park_name": name,
            "category": "park_overview",
            "title": f"{name} - overview",
            "text": overview,
        })

        fees = _json(park.get("entrance_fees"))
        if fees:
            fee_lines = "; ".join(
                f"{f.get('title')}: ${f.get('cost')} - {f.get('description', '')}"
                for f in fees
            )
            docs.append({
                "id": f"park-{code}-fees",
                "park_code": code,
                "park_name": name,
                "category": "fees",
                "title": f"{name} - entrance fees",
                "text": f"Entrance fees for {name}: {fee_lines}",
            })

        hours = _json(park.get("operating_hours"))
        for i, h in enumerate(hours):
            desc = h.get("description", "")
            if not desc:
                continue
            docs.append({
                "id": f"park-{code}-hours-{i}",
                "park_code": code,
                "park_name": name,
                "category": "operating_hours",
                "title": f"{name} - {h.get('name', 'operating hours')}",
                "text": f"{name} operating hours ({h.get('name', '')}): {desc}",
            })

        directions = park.get("directions_info", "")
        if directions:
            docs.append({
                "id": f"park-{code}-directions",
                "park_code": code,
                "park_name": name,
                "category": "directions",
                "title": f"{name} - directions",
                "text": f"Directions to {name}: {directions}",
            })

    return docs


def build_thingstodo_documents(entries):
    docs = []
    for entry in entries:
        related = _json(entry.get("related_parks"))
        park_code = related[0].get("parkCode", "") if related else ""
        park_name = related[0].get("fullName", "") if related else ""
        title = entry.get("title", "")
        short_desc = entry.get("short_description", "")
        duration = entry.get("duration", "")
        location = entry.get("location", "")
        season = ", ".join(_json(entry.get("season")))
        activities = _activity_names(_json(entry.get("activities")))

        text = f"{title}. {short_desc}"
        if location:
            text += f" Location: {location}."
        if duration:
            text += f" Typical duration: {duration}."
        if season:
            text += f" Best season: {season}."
        if activities:
            text += f" Related activities: {activities}."

        docs.append({
            "id": f"ttd-{entry.get('id')}",
            "park_code": park_code,
            "park_name": park_name,
            "category": "thing_to_do",
            "title": title,
            "text": text,
        })
    return docs


def build_alert_documents(alerts):
    docs = []
    for alert in alerts:
        docs.append({
            "id": f"alert-{alert.get('id')}",
            "park_code": alert.get("park_code", ""),
            "park_name": "",
            "category": "alert",
            "title": alert.get("title", ""),
            "text": f"{alert.get('category', 'Alert')}: {alert.get('title', '')}. {alert.get('description', '')}",
        })
    return docs


def _fetch_table(con, table):
    columns = [c[0] for c in con.execute(f"DESCRIBE {DATASET}.{table}").fetchall()]
    rows = con.execute(f"SELECT * FROM {DATASET}.{table}").fetchall()
    return [dict(zip(columns, row)) for row in rows]


def load_documents():
    con = duckdb.connect(str(DB_PATH), read_only=True)
    parks = _fetch_table(con, "parks")
    things_to_do = _fetch_table(con, "thingstodo")
    alerts = _fetch_table(con, "alerts")
    con.close()

    docs = (
        build_park_documents(parks)
        + build_thingstodo_documents(things_to_do)
        + build_alert_documents(alerts)
    )
    # drop anything that ended up with no real text (a few thingstodo entries
    # have no shortDescription at all)
    docs = [d for d in docs if d["text"].strip()]
    return docs


def build_text_index(docs):
    index = Index(
        text_fields=["title", "text"],
        keyword_fields=["park_code", "category"],
    )
    index.fit(docs)
    return index


def build_vector_index(docs, model=None):
    model = model or SentenceTransformer(EMBEDDING_MODEL)
    texts = [f"{d['title']} {d['text']}" for d in docs]
    vectors = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
    vectors = np.asarray(vectors)

    index = VectorSearch(keyword_fields=["park_code", "category"])
    index.fit(vectors, docs)
    return index


def main():
    docs = load_documents()
    (DATA_DIR / "documents.json").write_text(json.dumps(docs, indent=2))
    print(f"built {len(docs)} documents -> data/documents.json")

    text_index = build_text_index(docs)
    text_index.save(DATA_DIR / "text_index.pkl")
    print("saved data/text_index.pkl")

    vector_index = build_vector_index(docs)
    vector_index.save(DATA_DIR / "vector_index.pkl")
    print("saved data/vector_index.pkl")


if __name__ == "__main__":
    main()
