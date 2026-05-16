"""
NeuraQuery AI — Enterprise Document Q&A System
Stack: FastAPI + LangChain + FAISS + Groq LLM
"""

import os
import shutil
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Get API key from .env
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

# LangChain
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

app = FastAPI(
    title="NeuraQuery AI",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Frontend folder
app.mount("/static", StaticFiles(directory="frontend"), name="static")


# ─────────────────────────────────────────────────────────────
# STATE
# ─────────────────────────────────────────────────────────────

class RAGState:
    vectorstore: Optional[FAISS] = None
    doc_name: str = ""
    doc_pages: int = 0
    doc_chunks: int = 0


state = RAGState()


# ─────────────────────────────────────────────────────────────
# REQUEST MODELS
# ─────────────────────────────────────────────────────────────

class QuestionRequest(BaseModel):
    question: str


class QuestionResponse(BaseModel):
    answer: str
    sources: list[dict]
    doc_name: str


# ─────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────

@app.get("/")
async def home():
    return FileResponse("frontend/index.html")


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):

    allowed = {".pdf", ".docx", ".txt", ".doc"}

    suffix = Path(file.filename).suffix.lower()

    if suffix not in allowed:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type"
        )

    # Save uploaded file
    file_path = UPLOAD_DIR / file.filename

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Load document
    try:

        if suffix == ".pdf":
            loader = PyPDFLoader(str(file_path))

        elif suffix in {".docx", ".doc"}:
            loader = Docx2txtLoader(str(file_path))

        else:
            loader = TextLoader(str(file_path))

        documents = loader.load()

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Document loading failed: {str(e)}"
        )

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    if not chunks:
        raise HTTPException(
            status_code=400,
            detail="Document appears empty"
        )

    # Embeddings model
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )

    # Vector store
    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    # Save state
    state.vectorstore = vectorstore
    state.doc_name = file.filename
    state.doc_pages = len(documents)
    state.doc_chunks = len(chunks)

    return {
        "status": "success",
        "filename": file.filename,
        "pages": len(documents),
        "chunks": len(chunks),
        "message": "Document indexed successfully"
    }


@app.post("/ask", response_model=QuestionResponse)
async def ask_question(req: QuestionRequest):

    if state.vectorstore is None:
        raise HTTPException(
            status_code=400,
            detail="Please upload a document first"
        )

    if not req.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    # Retriever
    retriever = state.vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 5,
            "fetch_k": 10
        }
    )

    # GROQ LLM
    llm = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name="llama-3.1-8b-instant",
        temperature=0.2
    )

    # QA Chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={
            "prompt": build_prompt()
        }
    )

    # Generate answer
    result = qa_chain.invoke({
        "query": req.question
    })

    answer = result["result"]

    # Extract sources
    sources = []

    for doc in result.get("source_documents", []):

        page = doc.metadata.get("page", "?")

        snippet = (
            doc.page_content[:180]
            .replace("\n", " ")
            .strip()
        )

        sources.append({
            "page": page,
            "snippet": snippet + "..."
        })

    return QuestionResponse(
        answer=answer,
        sources=sources,
        doc_name=state.doc_name
    )


@app.get("/status")
async def status():

    return {
        "indexed": state.vectorstore is not None,
        "document": state.doc_name,
        "pages": state.doc_pages,
        "chunks": state.doc_chunks
    }


# ─────────────────────────────────────────────────────────────
# PROMPT
# ─────────────────────────────────────────────────────────────

def build_prompt():

    from langchain.prompts import PromptTemplate

    template = """
You are NeuraQuery AI,
an enterprise-grade AI document analyst.

Answer the user's question ONLY from the provided document context.

If the answer is unavailable in the document,
say:
"I could not find this information in the uploaded document."

Context:
{context}

Question:
{question}

Answer:
"""

    return PromptTemplate(
        template=template,
        input_variables=["context", "question"]
    )


# ─────────────────────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":

    import uvicorn

    print("\n🚀 NeuraQuery AI running on http://127.0.0.1:8000\n")

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=True
    )