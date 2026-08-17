"""
Compares the two prompt variants in prompts.py by running each over a
sample of ground-truth questions and having Groq act as an LLM judge,
scoring relevance and groundedness (1-5) of each answer against the
retrieved context. Whichever variant scores higher on average becomes
prompts.DEFAULT_VARIANT.

    python eval_rag.py --sample 40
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

import prompts
import rag
import search

load_dotenv()

DATA_DIR = Path(__file__).parent / "data"
JUDGE_MODEL = "openai/gpt-oss-120b"
SEED = 13

JUDGE_PROMPT = """You are grading an AI assistant's answer for a National Parks trip-planning app.

QUESTION: {question}

CONTEXT the assistant was given:
{context}

ASSISTANT'S ANSWER:
{answer}

Score the answer from 1 (bad) to 5 (excellent) on two dimensions:
- relevance: does it actually address the question?
- groundedness: does it stick to what's in CONTEXT, with no invented facts?

Respond with ONLY a JSON object like this, no other text:
{{"relevance": <1-5>, "groundedness": <1-5>}}
""".strip()


def sample_questions(n):
    with open(DATA_DIR / "ground_truth.csv") as f:
        rows = list(csv.DictReader(f))
    random.seed(SEED)
    return random.sample(rows, min(n, len(rows)))


def judge(client, question, context, answer_text):
    prompt = JUDGE_PROMPT.format(question=question, context=context, answer=answer_text)
    response = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    content = response.choices[0].message.content.strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start, end = content.find("{"), content.rfind("}")
        return json.loads(content[start:end + 1])


def evaluate_variant(client, variant, questions):
    relevance_scores, grounded_scores = [], []
    for row in tqdm(questions, desc=variant):
        result = rag.answer(row["question"], variant=variant)
        hits = search.search(row["question"], backend=rag.RETRIEVAL_BACKEND, num_results=rag.NUM_RESULTS)
        context = rag.build_context(hits)
        try:
            scores = judge(client, row["question"], context, result["answer"])
            relevance_scores.append(scores["relevance"])
            grounded_scores.append(scores["groundedness"])
        except Exception as e:
            print(f"judge failed on '{row['question']}': {e}")

    n = max(len(relevance_scores), 1)
    return {
        "variant": variant,
        "avg_relevance": sum(relevance_scores) / n,
        "avg_groundedness": sum(grounded_scores) / n,
        "n": len(relevance_scores),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=40)
    args = parser.parse_args()

    questions = sample_questions(args.sample)
    client = Groq(api_key=os.environ["GROQ_API_KEY"])

    results = [evaluate_variant(client, v, questions) for v in prompts.VARIANTS]

    print(f"\n{'variant':<12} {'avg_relevance':>14} {'avg_groundedness':>18} {'n':>5}")
    for r in results:
        print(f"{r['variant']:<12} {r['avg_relevance']:>14.2f} {r['avg_groundedness']:>18.2f} {r['n']:>5}")

    winner = max(results, key=lambda r: r["avg_relevance"] + r["avg_groundedness"])
    print(f"\nwinner: {winner['variant']}")


if __name__ == "__main__":
    main()
