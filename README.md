# Datasheet Q&A

Ask questions about component datasheets in plain English and get answers **with page citations**, from a local LLM. Nothing leaves the laptop. A hand-written test set measures how often it's right, and whether a mistake came from retrieval or from the model.

```
$ python -m dsqa.cli ask "What's the max input voltage of the LM2596?"
<answer> [lm2596 p.N]
(retrieved [...]; 12 ms retrieval, 1840 ms generation)
```

> **Status:** pipeline and evaluation harness built and unit-tested (7 tests on fixture datasheets, mocked LLM).
> TODO: add real datasheets, write the 30–50 question test set, and fill in the results table.

## How it works

```mermaid
flowchart LR
    PDF["Datasheet PDFs"] --> ING["ingest\nper-page text → 180-word chunks\n(never cross a page)"]
    ING --> IDX[("index\nchunks + embeddings")]
    Q["Question"] --> BM["BM25\n(exact tokens: VDD, I2C, tPD)"]
    Q --> DN["Dense\n(nomic-embed-text)"]
    IDX --> BM & DN
    BM & DN --> RRF["Reciprocal rank fusion\ntop-k chunks"]
    RRF --> LLM["Local LLM (Ollama)\nanswer only from excerpts,\ncite [doc p.N] or refuse"]
    LLM --> A["Answer + citations"]
    EV["eval/questions.jsonl\ngold doc, page, value"] -.-> SCORE["hit@k · MRR · accuracy\ncitation · refusal · latency"]
```

**Design choices**
- **Hybrid retrieval.** Datasheet questions are full of exact symbols (`VDD`, `tPD`, part numbers) that embeddings blur, so BM25 catches those and embeddings catch paraphrases. RRF merges the two rankings without tuning score scales.
- **Chunks stay on one page**, so every answer can cite a page you can check.
- **The model is told to refuse** (`NOT IN DATASHEET`), and the test set includes trap questions to measure it. A confident wrong spec is worse than no answer.
- **Errors are split** into retrieval failures (the gold page wasn't retrieved) and generation failures (it was, but the model still got it wrong). That shows which half to fix.

## Results

| Config | hit@1 | hit@5 | MRR | Answer acc. | Cites gold page | Refuses traps | p50 latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 + llama3.2:3b | | | | | | | |
| Dense + llama3.2:3b | | | | | | | |
| Hybrid + llama3.2:3b | | | | | | | |
| Hybrid + a bigger model | | | | | | | |

_N questions over M datasheets. Fill this in from `results/eval_log.jsonl`._

## Run it

```bash
pip install -r requirements.txt
brew install ollama && ollama serve &          # or the Ollama app
ollama pull llama3.2:3b && ollama pull nomic-embed-text

python -m dsqa.cli ingest datasheets/
python -m dsqa.cli ask "What is the ESP32 deep sleep current?"
python -m dsqa.cli eval --retrieval-only       # compares bm25 / dense / hybrid, no LLM
python -m dsqa.cli eval --mode hybrid --model llama3.2:3b
python -m unittest discover tests
```

## Layout

```
dsqa/ingest.py     PDF → page-tagged chunks
dsqa/retrieve.py   BM25, dense, reciprocal rank fusion
dsqa/qa.py         prompt, citation parsing, timing
dsqa/llm.py        tiny Ollama client (stdlib only)
dsqa/evaluate.py   scoring rules and metrics
eval/questions.jsonl   the test set (hand-written from the real PDFs)
tests/             unit tests on two made-up fixture datasheets
```

## What I learned

<!-- Your words, once you have results. Prompts: -->
- _Where did BM25 beat embeddings, and vice versa? Show an example question._
- _Which failures were retrieval and which were generation? What fixed each?_
- _How did table-heavy pages (electrical characteristics) extract from PDF, and what broke?_
- _Small vs. bigger model: accuracy vs. latency trade-off._
