"""
Generates a ground truth set for the retrieval evaluation: for a sample of
documents, ask Groq to write a few natural questions that document would
answer. eval_retrieval.py then checks whether each backend actually
retrieves the source document for its own question.

    python eval_ground_truth.py            # samples 150 docs, 3 questions each
    python eval_ground_truth.py --sample 50 --questions 2
"""
import argparse
import csv
import json
import os
import random
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from tqdm import tqdm

load_dotenv()

DATA_DIR = Path(__file__).parent / "data"
GEN_MODEL = "openai/gpt-oss-20b"
SEED = 13

PROMPT = """You help build test data for a National Parks trip-planning assistant.

Given the DOCUMENT below, write {n} short, natural questions a park visitor
might ask that this document alone answers. Vary the phrasing (don't just
reuse words from the document). Return ONLY the questions, one per line, no
numbering, no extra commentary.

DOCUMENT:
{text}
""".strip()


def sample_documents(docs, sample_size):
    random.seed(SEED)
    # stratify a bit by category so we don't just get thingstodo entries,
    # which dominate the corpus by count
    by_category = {}
    for d in docs:
        by_category.setdefault(d["category"], []).append(d)

    per_category = max(1, sample_size // len(by_category))
    sampled = []
    for cat_docs in by_category.values():
        sampled.extend(random.sample(cat_docs, min(per_category, len(cat_docs))))

    if len(sampled) > sample_size:
        sampled = random.sample(sampled, sample_size)
    return sampled


def generate_questions(client, doc, n):
    prompt = PROMPT.format(n=n, text=f"{doc['title']}: {doc['text']}")
    response = client.chat.completions.create(
        model=GEN_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
    )
    lines = response.choices[0].message.content.strip().splitlines()
    return [l.strip("- 0123456789.").strip() for l in lines if l.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=150)
    parser.add_argument("--questions", type=int, default=3)
    parser.add_argument("--out", default=str(DATA_DIR / "ground_truth.csv"))
    args = parser.parse_args()

    docs = json.loads((DATA_DIR / "documents.json").read_text())
    sampled = sample_documents(docs, args.sample)
    print(f"generating questions for {len(sampled)} of {len(docs)} documents")

    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    rows = []
    for doc in tqdm(sampled):
        try:
            questions = generate_questions(client, doc, args.questions)
        except Exception as e:
            print(f"skipping {doc['id']}: {e}")
            continue
        for q in questions:
            rows.append({"doc_id": doc["id"], "question": q})

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["doc_id", "question"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {len(rows)} ground truth rows -> {args.out}")


if __name__ == "__main__":
    main()
