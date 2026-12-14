"""Command line:
    python -m dsqa.cli ingest datasheets/
    python -m dsqa.cli ask "What is the max supply voltage of the ESP32?"
    python -m dsqa.cli eval --retrieval-only          # no LLM needed
    python -m dsqa.cli eval --model llama3.2:3b       # full eval
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from . import ingest, llm
from .evaluate import evaluate_answers, evaluate_retrieval, load_questions
from .qa import answer
from .retrieve import Retriever

INDEX = Path("index/chunks.jsonl")
VECS = Path("index/vectors.npy")


def get_retriever(mode, embed_model):
    chunks = ingest.load(INDEX)
    if mode == "bm25":
        return Retriever(chunks, "bm25")
    embed = llm.make_embedder(embed_model)
    vecs = np.load(VECS) if VECS.exists() else None
    if vecs is None or len(vecs) != len(chunks):
        print("embedding chunks (one time)...")
        vecs = embed([c.text for c in chunks])
        np.save(VECS, vecs)
    return Retriever(chunks, mode, embed, vecs)


def main():
    ap = argparse.ArgumentParser(prog="dsqa")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest"); p.add_argument("folder", type=Path)
    p = sub.add_parser("ask"); p.add_argument("question")
    p = sub.add_parser("eval")
    p.add_argument("--questions", type=Path, default=Path("eval/questions.jsonl"))
    p.add_argument("--retrieval-only", action="store_true")
    for p in sub.choices.values():
        p.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
        p.add_argument("--model", default="llama3.2:3b")
        p.add_argument("--embed-model", default="nomic-embed-text")
        p.add_argument("-k", type=int, default=5)
    a = ap.parse_args()

    if a.cmd == "ingest":
        chunks = ingest.ingest(a.folder)
        ingest.save(chunks, INDEX)
        VECS.unlink(missing_ok=True)
        print(f"{len(chunks)} chunks from {len({c.doc for c in chunks})} documents -> {INDEX}")

    elif a.cmd == "ask":
        out = answer(get_retriever(a.mode, a.embed_model), a.question, a.model, k=a.k)
        print(out["answer"])
        print(f"\n(retrieved {out['retrieved']}; {out['retrieval_ms']:.0f} ms retrieval, "
              f"{out['llm_ms']:.0f} ms generation)")

    elif a.cmd == "eval":
        qs = load_questions(a.questions)
        modes = ["bm25", "dense", "hybrid"] if a.retrieval_only and a.mode == "hybrid" else [a.mode]
        report = {"date": datetime.now().isoformat(timespec="seconds"), "questions": len(qs)}
        for m in modes:
            try:
                report[f"retrieval_{m}"] = evaluate_retrieval(get_retriever(m, a.embed_model), qs, k=a.k)
            except OSError as e:
                report[f"retrieval_{m}"] = f"skipped ({e})"
        if not a.retrieval_only:
            summary, rows = evaluate_answers(get_retriever(a.mode, a.embed_model), qs, a.model, k=a.k)
            report[f"answers_{a.mode}_{a.model}"] = summary
            Path("results").mkdir(exist_ok=True)
            Path("results/last_answers.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        print(json.dumps(report, indent=2))
        Path("results").mkdir(exist_ok=True)
        with open("results/eval_log.jsonl", "a") as f:
            f.write(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
