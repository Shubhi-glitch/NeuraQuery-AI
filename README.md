# NeuraQuery AI

[![tests](https://github.com/Shubhi-glitch/NeuraQuery-AI/actions/workflows/tests.yml/badge.svg)](https://github.com/Shubhi-glitch/NeuraQuery-AI/actions/workflows/tests.yml)

Ask questions about a document in plain English and get an answer with the passages it came from.
Built with FastAPI, LangChain, FAISS and Llama 3.1 on Groq.

![NeuraQuery home screen](docs/home.png)

## How it works

```mermaid
flowchart LR
    A[PDF, DOCX or TXT] --> B[800-character chunks<br/>120 overlap]
    B --> C[MiniLM embeddings<br/>run locally]
    C --> D[(FAISS index)]
    Q[Question] --> E[5 relevant, varied chunks<br/>MMR search]
    D --> E
    E --> F[Llama 3.1 on Groq]
    F --> G[Answer and sources]
```

The model is told to use only the retrieved passages, and to say so when the answer is not in the document.

## Run it

Needs Python 3.11 or newer and a free [Groq API key](https://console.groq.com).

```bash
git clone https://github.com/Shubhi-glitch/NeuraQuery-AI.git
cd NeuraQuery-AI
pip install -r requirements.txt
cp .env.example .env        # then add your GROQ_API_KEY
python app.py
```

Open http://localhost:8000. The first upload downloads the embedding model, about 90 MB.

## API

| Method | Path | Does |
|---|---|---|
| POST | `/upload` | Reads and indexes a document (up to 20 MB) |
| POST | `/ask` | `{"question": "..."}` returns the answer, page numbers and snippets |
| GET | `/status` | Shows which document is loaded |

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

They cover retrieval, all three file types, damaged files and missing keys. The embedding model and the LLM are replaced with stand-ins, so tests need no key.

## Limits

- One document at a time, kept in memory and shared by everyone using the server. It is a single-user demo.
- Scanned PDFs have no text to read, so they need OCR first.
- Answer quality has not been benchmarked yet. Next step: a small set of question and answer pairs to measure retrieval.
