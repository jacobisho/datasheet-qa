"""PDF/text datasheets -> page-tagged chunks.

Chunks never cross a page boundary, so every answer can cite an exact page.
"""
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Chunk:
    id: int
    doc: str      # file stem, e.g. "esp32_datasheet"
    page: int     # 1-based page number
    text: str


def read_pages(path: Path) -> list[str]:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader  # imported lazily so tests run without pypdf
        return [p.extract_text() or "" for p in PdfReader(path).pages]
    # .txt fixtures: pages separated by form feeds
    return path.read_text().split("\f")


def clean(text: str) -> str:
    text = re.sub(r"-\n(?=[a-z])", "", text)       # re-join hyphenated line breaks
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def chunk_page(text: str, max_words=180, overlap=40) -> list[str]:
    """Split one page into overlapping windows of words. Tables survive better with
    word windows than with sentence splitting, since table rows have no full stops."""
    words = text.split()
    if len(words) <= max_words:
        return [text] if words else []
    out, step = [], max_words - overlap
    for s in range(0, len(words), step):
        out.append(" ".join(words[s:s + max_words]))
        if s + max_words >= len(words):
            break
    return out


def ingest(folder: Path, max_words=180, overlap=40) -> list[Chunk]:
    chunks = []
    files = sorted([*folder.glob("*.pdf"), *folder.glob("*.txt")])
    for f in files:
        for pno, page in enumerate(read_pages(f), start=1):
            for piece in chunk_page(clean(page), max_words, overlap):
                chunks.append(Chunk(len(chunks), f.stem, pno, piece))
    return chunks


def save(chunks: list[Chunk], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(asdict(c)) for c in chunks))


def load(path: Path) -> list[Chunk]:
    return [Chunk(**json.loads(line)) for line in path.read_text().splitlines() if line]
