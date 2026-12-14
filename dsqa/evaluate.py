"""Score retrieval and answers against a hand-made test set (eval/questions.jsonl).

Each line: {"id", "question", "doc", "page", "answer", "type"}
  type "numeric"       answer is a number (in the datasheet's units); correct if any number
                       in the model's reply is within 2% of it
  type "text"          answer is a list of keywords; correct if all appear
  type "unanswerable"  not in the datasheet; correct if the model refuses

Metrics:
  hit@k      gold page is among the top-k retrieved chunks (retrieval quality, no LLM needed)
  MRR        mean reciprocal rank of the gold page
  accuracy   answer judged correct by the rules above
  cited      model's citation includes the gold page
  refusal    unanswerable questions correctly refused
"""
import json
import re
from pathlib import Path

from .qa import REFUSAL, answer

NUM = re.compile(r"-?\d+(?:\.\d+)?")


def load_questions(path: Path) -> list[dict]:
    qs = [json.loads(l) for l in path.read_text().splitlines() if l.strip() and not l.startswith("//")]
    return [q for q in qs if not q.get("todo")]


def numbers(text: str) -> list[float]:
    return [float(x) for x in NUM.findall(text.replace(",", ""))]


def is_correct(q: dict, reply: str) -> bool:
    if q["type"] == "unanswerable":
        return REFUSAL in reply.upper()
    if REFUSAL in reply.upper():
        return False
    if q["type"] == "numeric":
        gold = float(q["answer"])
        return any(abs(v - gold) <= 0.02 * abs(gold) + 1e-9 for v in numbers(reply))
    return all(k.lower() in reply.lower() for k in q["answer"])


def gold_rank(q, retrieved):
    for r, (doc, page) in enumerate(retrieved, start=1):
        if doc == q["doc"] and page == q["page"]:
            return r
    return None


def evaluate_retrieval(retriever, questions, k=5, scope_doc=False):
    rows = []
    for q in questions:
        if q["type"] == "unanswerable":
            continue
        hits = retriever.search(q["question"], k=k, doc=q["doc"] if scope_doc else None)
        rows.append(gold_rank(q, [(c.doc, c.page) for c, _ in hits]))
    n = len(rows) or 1
    return {"n": len(rows),
            "hit@1": sum(r == 1 for r in rows) / n,
            f"hit@{k}": sum(r is not None for r in rows) / n,
            "mrr": sum(1 / r for r in rows if r) / n}


def evaluate_answers(retriever, questions, model, k=5):
    results = []
    for q in questions:
        out = answer(retriever, q["question"], model, k=k)
        results.append({**q, **out, "correct": is_correct(q, out["answer"]),
                        "rank": gold_rank(q, out["retrieved"]),
                        "cited": (q["doc"], q["page"]) in out["citations"]})
    ans = [r for r in results if r["type"] != "unanswerable"]
    una = [r for r in results if r["type"] == "unanswerable"]
    lat = sorted(r["retrieval_ms"] + r["llm_ms"] for r in results)
    summary = {
        "n": len(results),
        "accuracy": sum(r["correct"] for r in ans) / max(len(ans), 1),
        "cited_gold_page": sum(r["cited"] for r in ans) / max(len(ans), 1),
        "refusal_rate_unanswerable": sum(r["correct"] for r in una) / max(len(una), 1) if una else None,
        "p50_latency_ms": lat[len(lat) // 2] if lat else None,
        # Wrong answers where retrieval found the page = generation problem; otherwise retrieval problem.
        "errors_generation": sum(1 for r in ans if not r["correct"] and r["rank"]),
        "errors_retrieval": sum(1 for r in ans if not r["correct"] and not r["rank"]),
    }
    return summary, results
