"""Retrieve, then answer with page citations, or say the datasheet doesn't cover it."""
import re
import time

from . import llm
from .retrieve import Retriever

SYSTEM = """You answer questions about electronic component datasheets.
Rules:
- Use ONLY the excerpts provided. Each starts with a tag like [esp32 p.12].
- Give the value with units and conditions (min/typ/max, temperature, supply) when shown.
- End with the tag(s) of the excerpt(s) you used, e.g. [esp32 p.12].
- If the excerpts don't contain the answer, reply exactly: NOT IN DATASHEET"""

REFUSAL = "NOT IN DATASHEET"
CITE = re.compile(r"\[([\w\-. ]+?) p\.(\d+)\]")


def build_prompt(question, hits):
    ctx = "\n\n".join(f"[{c.doc} p.{c.page}]\n{c.text}" for c, _ in hits)
    return f"Excerpts:\n\n{ctx}\n\nQuestion: {question}"


def answer(retriever: Retriever, question: str, model: str, k=5, doc=None) -> dict:
    t0 = time.perf_counter()
    hits = retriever.search(question, k=k, doc=doc)
    t1 = time.perf_counter()
    text = llm.chat(model, SYSTEM, build_prompt(question, hits))
    t2 = time.perf_counter()
    return {
        "answer": text.strip(),
        "citations": [(d, int(p)) for d, p in CITE.findall(text)],
        "retrieved": [(c.doc, c.page) for c, _ in hits],
        "retrieval_ms": (t1 - t0) * 1000,
        "llm_ms": (t2 - t1) * 1000,
    }
