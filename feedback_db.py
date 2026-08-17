"""
Tiny SQLite log of every question asked and the thumbs up/down feedback it
got, used by app.py. This is the "monitoring" piece of the rubric - no
dashboard on top of it for this pass, just the raw feedback log.
"""
import sqlite3
from contextlib import closing
from pathlib import Path

DB_PATH = Path(__file__).parent / "data" / "feedback.db"


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                sources TEXT,
                backend TEXT,
                variant TEXT,
                latency_seconds REAL,
                feedback INTEGER
            )
        """)
        conn.commit()


def log_interaction(question, answer, sources, backend, variant, latency_seconds):
    with closing(sqlite3.connect(DB_PATH)) as conn:
        cursor = conn.execute(
            """INSERT INTO interactions
               (question, answer, sources, backend, variant, latency_seconds)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (question, answer, ",".join(sources), backend, variant, latency_seconds),
        )
        conn.commit()
        return cursor.lastrowid


def record_feedback(interaction_id, feedback):
    """feedback: 1 for thumbs up, -1 for thumbs down"""
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.execute(
            "UPDATE interactions SET feedback = ? WHERE id = ?",
            (feedback, interaction_id),
        )
        conn.commit()
