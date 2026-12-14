"""Minimal Ollama client (local models, no API keys, nothing leaves the laptop).
Install Ollama, then:  ollama pull llama3.2:3b && ollama pull nomic-embed-text
"""
import json
import os
import urllib.request

import numpy as np

HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")


def _post(path, payload, timeout=300):
    req = urllib.request.Request(HOST + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def chat(model: str, system: str, user: str, temperature=0.0) -> str:
    r = _post("/api/chat", {"model": model, "stream": False, "options": {"temperature": temperature},
                            "messages": [{"role": "system", "content": system},
                                         {"role": "user", "content": user}]})
    return r["message"]["content"]


def make_embedder(model="nomic-embed-text", batch=32):
    def embed(texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch):
            out += _post("/api/embed", {"model": model, "input": texts[i:i + batch]})["embeddings"]
        return np.array(out, dtype=np.float32)
    return embed
