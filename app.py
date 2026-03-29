"""
RAG Boilerplate — Retrieval-Augmented Generation made simple.

Upload documents, ask questions, get answers with sources.
Works with any OpenAI-compatible LLM.
"""

import os
import hashlib
from pathlib import Path

import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv
from openai import OpenAI
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

load_dotenv()

# ── Configuration ──────────────────────────────────────────────────────────

LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
TOP_K = int(os.getenv("TOP_K", "5"))

# ── Clients ────────────────────────────────────────────────────────────────

client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
chroma = chromadb.PersistentClient(path=CHROMA_DIR)
collection = chroma.get_or_create_collection(
    name="documents",
    metadata={"hnsw:space": "cosine"},
)

app = FastAPI(title="RAG Boilerplate", version="1.0.0")


# ── Chunking ───────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
        if start < 0:
            start = 0
    return chunks


# ── Embedding ──────────────────────────────────────────────────────────────

def get_embeddings(texts: list[str]) -> list[list[float]]:
    """Get embeddings from OpenAI-compatible API."""
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [d.embedding for d in resp.data]


# ── Document Management ───────────────────────────────────────────────────

def doc_id(text: str) -> str:
    """Generate document ID from content hash."""
    return hashlib.md5(text.encode()).hexdigest()[:12]


@app.post("/upload", summary="Upload a document")
async def upload_document(file: UploadFile = File(...)):
    """Upload a text file and add it to the knowledge base."""
    if not file.filename:
        raise HTTPException(400, "No filename")

    content = await file.read()
    text = content.decode("utf-8", errors="replace")

    if not text.strip():
        raise HTTPException(400, "Empty file")

    chunks = chunk_text(text)
    embeddings = get_embeddings(chunks)

    ids = [f"{doc_id(text)}_{i}" for i in range(len(chunks))]
    metadatas = [{"source": file.filename, "chunk": i} for i in range(len(chunks))]

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return {
        "status": "ok",
        "file": file.filename,
        "chunks": len(chunks),
        "total_docs": collection.count(),
    }


@app.post("/upload-text", summary="Upload raw text")
async def upload_text(body: dict):
    """Add raw text to the knowledge base."""
    text = body.get("text", "")
    source = body.get("source", "manual")

    if not text.strip():
        raise HTTPException(400, "Empty text")

    chunks = chunk_text(text)
    embeddings = get_embeddings(chunks)

    ids = [f"{doc_id(source)}_{i}" for i in range(len(chunks))]
    metadatas = [{"source": source, "chunk": i} for i in range(len(chunks))]

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return {"status": "ok", "chunks": len(chunks), "total_docs": collection.count()}


# ── Query ──────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    top_k: int = TOP_K


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]


@app.post("/query", response_model=QueryResponse, summary="Ask a question")
async def query(req: QueryRequest):
    """Ask a question about your documents."""
    if collection.count() == 0:
        raise HTTPException(400, "No documents uploaded yet")

    # 1. Embed the question
    query_embedding = get_embeddings([req.question])[0]

    # 2. Search similar chunks
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=req.top_k,
    )

    docs = results["documents"][0]
    metadatas = results["metadatas"][0]

    # 3. Build context
    context = "\n\n---\n\n".join(docs)

    # 4. Ask LLM
    system = (
        "You are a helpful assistant. Answer the question based on the provided context. "
        "If the context doesn't contain enough information, say so. "
        "Always cite which sources you used."
    )

    user_msg = f"Context:\n{context}\n\nQuestion: {req.question}"

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.3,
        max_tokens=1024,
    )

    answer = response.choices[0].message.content or "No answer"

    # 5. Collect sources
    sources = [
        {"source": m.get("source", "?"), "chunk": m.get("chunk", 0), "preview": d[:100]}
        for m, d in zip(metadatas, docs)
    ]

    return QueryResponse(answer=answer, sources=sources)


# ── Stats ──────────────────────────────────────────────────────────────────

@app.get("/stats", summary="Knowledge base stats")
async def stats():
    """Get statistics about the knowledge base."""
    return {
        "total_chunks": collection.count(),
        "embedding_model": EMBEDDING_MODEL,
        "llm_model": LLM_MODEL,
        "chunk_size": CHUNK_SIZE,
        "top_k": TOP_K,
    }


# ── UI ─────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def ui():
    """Simple web UI for testing."""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>RAG Boilerplate</title>
        <style>
            body { font-family: system-ui; max-width: 800px; margin: 50px auto; padding: 20px; }
            textarea { width: 100%; height: 100px; margin: 10px 0; }
            input, button { padding: 10px; margin: 5px 0; }
            .answer { background: #f5f5f5; padding: 20px; border-radius: 8px; margin: 20px 0; }
            .source { color: #666; font-size: 0.9em; }
            #result { white-space: pre-wrap; }
        </style>
    </head>
    <body>
        <h1>🧠 RAG Boilerplate</h1>

        <h3>Upload Document</h3>
        <input type="file" id="fileInput" accept=".txt,.md,.py,.js,.json">
        <button onclick="upload()">Upload</button>
        <div id="uploadStatus"></div>

        <h3>Ask a Question</h3>
        <textarea id="question" placeholder="Ask something about your documents..."></textarea>
        <button onclick="ask()">Ask</button>

        <div id="result" class="answer" style="display:none"></div>
        <div id="sources"></div>

        <script>
            async function upload() {
                const file = document.getElementById('fileInput').files[0];
                if (!file) return;
                const form = new FormData();
                form.append('file', file);
                const resp = await fetch('/upload', { method: 'POST', body: form });
                const data = await resp.json();
                document.getElementById('uploadStatus').textContent =
                    `✅ Uploaded: ${data.chunks} chunks. Total: ${data.total_docs}`;
            }

            async function ask() {
                const q = document.getElementById('question').value;
                if (!q) return;
                document.getElementById('result').style.display = 'block';
                document.getElementById('result').textContent = 'Thinking...';
                const resp = await fetch('/query', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({question: q}),
                });
                const data = await resp.json();
                document.getElementById('result').textContent = data.answer;
                document.getElementById('sources').innerHTML =
                    data.sources.map(s => `<div class="source">📄 ${s.source} (chunk ${s.chunk}): ${s.preview}...</div>`).join('');
            }
        </script>
    </body>
    </html>
    """
