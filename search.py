"""
Thin wrapper around the two indexes built by build_index.py, so the rest of
the app doesn't care whether it's talking to the keyword index or the
embedding index.
"""
import pickle
from functools import lru_cache
from pathlib import Path

from sentence_transformers import SentenceTransformer

from build_index import EMBEDDING_MODEL

DATA_DIR = Path(__file__).parent / "data"


@lru_cache(maxsize=1)
def _load_text_index():
    with open(DATA_DIR / "text_index.pkl", "rb") as f:
        return pickle.load(f)


@lru_cache(maxsize=1)
def _load_vector_index():
    with open(DATA_DIR / "vector_index.pkl", "rb") as f:
        return pickle.load(f)


@lru_cache(maxsize=1)
def _load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)


def search_text(query, num_results=5):
    index = _load_text_index()
    return index.search(query, boost_dict={"title": 2.0}, num_results=num_results)


def search_vector(query, num_results=5):
    index = _load_vector_index()
    model = _load_embedding_model()
    query_vector = model.encode(query, normalize_embeddings=True)
    return index.search(query_vector, num_results=num_results)


def search_hybrid(query, num_results=5, pool_size=20, k=60):
    """
    Best-practice hybrid retrieval: fuse the text and vector rankings with
    Reciprocal Rank Fusion (RRF) instead of trusting either backend alone.
    Each backend contributes a larger candidate pool (`pool_size`); a
    document's fused score is the sum of 1/(k + rank) across the backends it
    appears in, so a doc ranked highly by both wins over one only one
    backend liked.
    """
    text_hits = search_text(query, num_results=pool_size)
    vector_hits = search_vector(query, num_results=pool_size)

    scores = {}
    docs = {}
    for hits in (text_hits, vector_hits):
        for rank, doc in enumerate(hits, start=1):
            doc_id = doc["id"]
            docs[doc_id] = doc
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    ranked_ids = sorted(scores, key=scores.get, reverse=True)
    return [docs[doc_id] for doc_id in ranked_ids[:num_results]]


BACKENDS = {
    "text": search_text,
    "vector": search_vector,
    "hybrid": search_hybrid,
}


def search(query, backend="text", num_results=5):
    return BACKENDS[backend](query, num_results=num_results)
