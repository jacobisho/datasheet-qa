"""Unit tests on two made-up datasheets (tests/fixtures). No Ollama needed: the LLM is mocked.
Run:  python -m unittest discover tests
"""
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from dsqa import ingest, qa
from dsqa.evaluate import evaluate_answers, evaluate_retrieval, is_correct
from dsqa.retrieve import Retriever, rrf, tokenize

FIX = Path(__file__).parent / "fixtures"

QUESTIONS = [
    {"id": "q1", "question": "What is the absolute maximum input voltage?", "doc": "fakereg100", "page": 2, "answer": 16, "type": "numeric"},
    {"id": "q2", "question": "Typical dropout voltage at 500 mA?", "doc": "fakereg100", "page": 3, "answer": 280, "type": "numeric"},
    {"id": "q3", "question": "Max I2C clock speed?", "doc": "fakemcu8", "page": 2, "answer": 400, "type": "numeric"},
    {"id": "q4", "question": "What is the VDD supply range?", "doc": "fakemcu8", "page": 3, "answer": ["1.8", "5.5"], "type": "text"},
    {"id": "q5", "question": "Does it have a CAN bus?", "doc": "fakemcu8", "page": 0, "answer": None, "type": "unanswerable"},
]


def hash_embed(texts):
    """Deterministic stand-in for a real embedding model: hashed bag of words."""
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in tokenize(t):
            out[i, hash(w) % 64] += 1
    return out


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chunks = ingest.ingest(FIX)

    def test_chunks_keep_pages(self):
        pages = {(c.doc, c.page) for c in self.chunks}
        self.assertEqual(pages, {("fakereg100", 1), ("fakereg100", 2), ("fakereg100", 3),
                                 ("fakemcu8", 1), ("fakemcu8", 2), ("fakemcu8", 3)})

    def test_long_page_is_split_with_overlap(self):
        pieces = ingest.chunk_page(" ".join(f"w{i}" for i in range(400)), max_words=180, overlap=40)
        self.assertEqual(len(pieces), 3)
        self.assertEqual(pieces[0].split()[-40:], pieces[1].split()[:40])

    def test_bm25_finds_gold_page(self):
        r = evaluate_retrieval(Retriever(self.chunks, "bm25"), QUESTIONS, k=1)
        self.assertEqual(r["hit@1"], 1.0)

    def test_hybrid_runs(self):
        r = Retriever(self.chunks, "hybrid", hash_embed)
        top = r.search("I2C clock speed", k=1)[0][0]
        self.assertEqual((top.doc, top.page), ("fakemcu8", 2))

    def test_rrf_prefers_agreement(self):
        a, b = np.array([3.0, 2.0, 1.0]), np.array([1.0, 3.0, 2.0])
        self.assertEqual(int(np.argmax(rrf(a, b))), 1)

    def test_scoring_rules(self):
        num = QUESTIONS[1]
        self.assertTrue(is_correct(num, "Typical dropout is 280 mV [fakereg100 p.3]"))
        self.assertFalse(is_correct(num, "Typical dropout is 400 mV"))
        self.assertTrue(is_correct(QUESTIONS[3], "VDD is 1.8 V to 5.5 V"))
        self.assertTrue(is_correct(QUESTIONS[4], "NOT IN DATASHEET"))
        self.assertFalse(is_correct(QUESTIONS[0], "NOT IN DATASHEET"))

    def test_answer_flow_with_mock_llm(self):
        replies = {"q1": "16 V [fakereg100 p.2]", "q2": "280 mV typ [fakereg100 p.3]",
                   "q3": "400 kHz [fakemcu8 p.2]", "q4": "1.8 V to 5.5 V [fakemcu8 p.3]",
                   "q5": "NOT IN DATASHEET"}
        by_q = {q["question"]: replies[q["id"]] for q in QUESTIONS}

        def fake_chat(model, system, user, temperature=0.0):
            return by_q[user.rsplit("Question: ", 1)[1]]

        with mock.patch.object(qa.llm, "chat", fake_chat):
            summary, rows = evaluate_answers(Retriever(self.chunks, "bm25"), QUESTIONS, "mock")
        self.assertEqual(summary["accuracy"], 1.0)
        self.assertEqual(summary["cited_gold_page"], 1.0)
        self.assertEqual(summary["refusal_rate_unanswerable"], 1.0)


if __name__ == "__main__":
    unittest.main()
