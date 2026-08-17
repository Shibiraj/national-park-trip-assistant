"""
Compares the three retrieval backends - minsearch text index, sentence-
embedding index, and a hybrid (RRF fusion of both, see search.search_hybrid)
- on the ground truth from eval_ground_truth.py, using Hit Rate and Mean
Reciprocal Rank (MRR) at k=5. Whichever wins becomes RETRIEVAL_BACKEND in
rag.py.

    python eval_retrieval.py
"""
import csv
from pathlib import Path

import search

DATA_DIR = Path(__file__).parent / "data"
K = 5


def load_ground_truth():
    with open(DATA_DIR / "ground_truth.csv") as f:
        return list(csv.DictReader(f))


def evaluate(backend, ground_truth):
    hits = 0
    reciprocal_ranks = []

    for row in ground_truth:
        results = search.search(row["question"], backend=backend, num_results=K)
        ids = [r["id"] for r in results]

        if row["doc_id"] in ids:
            hits += 1
            rank = ids.index(row["doc_id"]) + 1
            reciprocal_ranks.append(1 / rank)
        else:
            reciprocal_ranks.append(0)

    n = len(ground_truth)
    return {
        "backend": backend,
        "hit_rate": hits / n,
        "mrr": sum(reciprocal_ranks) / n,
    }


def main():
    ground_truth = load_ground_truth()
    print(f"evaluating on {len(ground_truth)} ground truth questions, k={K}\n")

    results = [evaluate(b, ground_truth) for b in ("text", "vector", "hybrid")]

    print(f"{'backend':<10} {'hit_rate':>10} {'mrr':>10}")
    for r in results:
        print(f"{r['backend']:<10} {r['hit_rate']:>10.3f} {r['mrr']:>10.3f}")

    winner = max(results, key=lambda r: r["mrr"])
    print(f"\nwinner: {winner['backend']} (by MRR)")


if __name__ == "__main__":
    main()
