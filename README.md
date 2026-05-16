# Lexis — Document Q&A Bot (RAG)

Query any PDF, DOCX, or TXT with natural language.  
Powered by **LangChain + FAISS + Claude Sonnet + MiniLM embeddings**.

```
docqa/
├── backend/
│   ├── app.py            ← FastAPI server + RAG pipeline
│   └── requirements.txt  ← Python dependencies
└── frontend/
    └── index.html        ← Standalone UI (open in browser or served by FastAPI)
```

---

## Setup

### 1. Clone / enter the project
```bash
cd docqa/backend
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```
> First run downloads the MiniLM embedding model (~90 MB). No API key needed for embeddings.

### 4. Set your Anthropic API key
```bash
export ANTHROPIC_API_KEY="sk-ant-..."   # Linux/Mac
set ANTHROPIC_API_KEY=sk-ant-...        # Windows CMD
```

### 5. Run the server
```bash
python app.py
# → http://localhost:8000
```

### 6. Open the UI
Open `frontend/index.html` in your browser **or** visit `http://localhost:8000`.

---

## How RAG Works

```
Your PDF
   │
   ▼
[Text Splitter]  ─── 800-char chunks, 120 overlap
   │
   ▼
[MiniLM Embeddings]  ─── free, local, no API key
   │
   ▼
[FAISS Vector Index]  ─── fast cosine similarity search
   │
Your Question ──► [Retriever]  ─── top-5 MMR chunks
                       │
                       ▼
               [Claude Sonnet]  ─── grounded answer
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/upload` | Upload PDF/DOCX/TXT → builds FAISS index |
| POST | `/ask` | `{ "question": "..." }` → returns answer + sources |
| GET | `/status` | Check if a document is indexed |

---

## Swap the LLM

To use **OpenAI GPT-4** instead of Claude:
```python
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o", api_key="sk-...")
```

To use **Google Gemini**:
```python
from langchain_google_genai import ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", google_api_key="...")
```

---

## Tips for Best Results

- **Contracts** — Ask about parties, obligations, deadlines, penalty clauses
- **Research reports** — Ask for methodology, findings, recommendations
- **Manuals** — Ask for specific procedures or troubleshooting steps
- **Be specific** — "What is the payment term in section 4?" beats "Tell me about payments"
