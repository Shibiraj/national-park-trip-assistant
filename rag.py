"""
The actual RAG flow: retrieve -> build prompt -> call Groq -> answer.

Defaults (retrieval backend, prompt variant, model) are the winners picked
by eval_retrieval.py / eval_rag.py - see the RETRIEVAL_BACKEND and
prompts.DEFAULT_VARIANT constants below.
"""
import os
import time

from dotenv import load_dotenv
from groq import Groq

import prompts
import search

load_dotenv()

# Winner of eval_retrieval.py's Hit Rate / MRR comparison (text vs. vector
# vs. hybrid RRF fusion of both - see search.py).
RETRIEVAL_BACKEND = "vector"
ANSWER_MODEL = "openai/gpt-oss-120b"
NUM_RESULTS = 5

_client = None


def _groq_client():
    global _client
    if _client is None:
        _client = Groq(api_key=os.environ["GROQ_API_KEY"])
    return _client


def build_context(hits):
    parts = []
    for h in hits:
        park = h.get("park_name") or h.get("park_code") or "Unknown park"
        parts.append(f"[{park} | {h.get('category')}] {h.get('title')}: {h.get('text')}")
    return "\n\n".join(parts)


def answer(question, backend=RETRIEVAL_BACKEND, variant=None, num_results=NUM_RESULTS):
    variant = variant or prompts.DEFAULT_VARIANT
    hits = search.search(question, backend=backend, num_results=num_results)
    context = build_context(hits)
    prompt = prompts.VARIANTS[variant].format(context=context, question=question)

    start = time.time()
    response = _groq_client().chat.completions.create(
        model=ANSWER_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    latency = time.time() - start

    return {
        "question": question,
        "answer": response.choices[0].message.content.strip(),
        "sources": [h["id"] for h in hits],
        "source_park_codes": {h["id"]: h.get("park_code", "") for h in hits},
        "backend": backend,
        "variant": variant,
        "latency_seconds": latency,
    }


if __name__ == "__main__":
    result = answer("What activities can I do at Yellowstone?")
    print(result["answer"])
    print("\nsources:", result["sources"])
