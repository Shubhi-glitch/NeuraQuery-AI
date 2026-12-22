import io

import pytest
from docx import Document as Docx
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings

import app as neuraquery

WORDS = ["refund", "payment", "holiday", "laptop"]


class KeywordEmbeddings(Embeddings):
    """A tiny stand-in for MiniLM: one dimension per known word, so relevance is predictable."""

    def embed_query(self, text):
        return [0.1 + text.lower().count(w) for w in WORDS]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(neuraquery, "get_embeddings", KeywordEmbeddings)
    monkeypatch.setattr(neuraquery.state, "index", None)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    return TestClient(neuraquery.app)


def upload(client, name, content):
    return client.post("/upload", files={"file": (name, content)})


def test_relevant_text_reaches_the_model_and_the_sources(client, monkeypatch):
    prompts = []
    monkeypatch.setattr(neuraquery, "ask_llm", lambda prompt: prompts.append(prompt) or "Within 30 days.")
    filler = "\n\n".join(f"Holiday calendar entry {i}. " + "holiday " * 90 for i in range(30))
    refunds = "Refund requests are accepted within 30 days. " * 17
    upload(client, "policy.txt", f"{filler}\n\n{refunds}".encode())

    body = client.post("/ask", json={"question": "What is the refund window?"}).json()
    assert "within 30 days" in prompts[0]
    assert body["answer"] == "Within 30 days."
    assert "Refund requests" in body["sources"][0]["snippet"]
    assert body["doc_name"] == "policy.txt"


def test_docx_is_supported(client):
    buffer = io.BytesIO()
    doc = Docx()
    doc.add_paragraph("Each employee receives one laptop.")
    doc.save(buffer)
    assert upload(client, "it.docx", buffer.getvalue()).json()["chunks"] == 1
    assert client.get("/status").json()["indexed"] is True


@pytest.mark.parametrize("name, content", [("a.exe", b"x"), ("empty.txt", b"  "), ("broken.pdf", b"not a pdf")])
def test_unusable_files_get_a_clear_400(client, name, content):
    assert upload(client, name, content).status_code == 400


def test_file_name_cannot_choose_where_it_is_saved(client, tmp_path):
    assert upload(client, "../../escape.txt", b"payment terms").json()["filename"] == "escape.txt"


def test_asking_too_early_or_without_a_key(client):
    assert client.post("/ask", json={"question": "hi"}).status_code == 400
    upload(client, "a.txt", b"payment terms")
    assert client.post("/ask", json={"question": " "}).status_code == 400
    assert client.post("/ask", json={"question": "payment?"}).status_code == 503


def test_page_is_served(client):
    assert "NeuraQuery" in client.get("/").text
