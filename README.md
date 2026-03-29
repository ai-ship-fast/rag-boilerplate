# 🧠 RAG Boilerplate

Retrieval-Augmented Generation made simple. Upload documents, ask questions, get answers with sources.

Works with any OpenAI-compatible LLM (OpenAI, Gemini, Claude, local models).

## Features

- 📄 **Document upload** — TXT, MD, code files
- 🔍 **Vector search** — ChromaDB with cosine similarity
- 💬 **Q&A with sources** — LLM answers citing where it found info
- 🌐 **Web UI** — simple interface for testing
- 🐳 **Docker-ready** — deploy in one command
- 🔌 **Any LLM provider** — OpenAI, OpenRouter, Ollama, Gemini

## Quick Start

```bash
git clone https://github.com/ai-ship-fast/rag-boilerplate.git
cd rag-boilerplate

pip install -r requirements.txt
cp .env.example .env
# Edit .env with your API key

uvicorn app:app --reload
```

Open http://localhost:8000 for the web UI.

### With Docker

```bash
docker compose up -d
```

## API

### Upload Document

```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@my_document.txt"
```

### Upload Text

```bash
curl -X POST http://localhost:8000/upload-text \
  -H "Content-Type: application/json" \
  -d '{"text": "Your knowledge here...", "source": "manual"}'
```

### Ask a Question

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is this project about?"}'
```

Response:

```json
{
  "answer": "This project is about...",
  "sources": [
    {"source": "doc.txt", "chunk": 0, "preview": "This project is about..."}
  ]
}
```

### Stats

```bash
curl http://localhost:8000/stats
```

## Configuration

| Variable | Description | Default |
|----------|-------------|---------|
| `LLM_API_KEY` | API key for your LLM | — |
| `LLM_BASE_URL` | OpenAI-compatible endpoint | `https://api.openai.com/v1` |
| `LLM_MODEL` | Model for Q&A | `gpt-4o-mini` |
| `EMBEDDING_MODEL` | Model for embeddings | `text-embedding-3-small` |
| `CHROMA_DIR` | Vector DB storage path | `./chroma_db` |
| `CHUNK_SIZE` | Characters per chunk | `500` |
| `CHUNK_OVERLAP` | Overlap between chunks | `50` |
| `TOP_K` | Chunks to retrieve | `5` |

### Provider Examples

**OpenAI:**
```env
LLM_BASE_URL=https://api.openai.com/v1
EMBEDDING_MODEL=text-embedding-3-small
```

**Local Ollama:**
```env
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=llama3
EMBEDDING_MODEL=nomic-embed-text
```

**OpenRouter:**
```env
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=anthropic/claude-3.5-sonnet
```

## How It Works

```
Document → Chunk → Embed → Store in ChromaDB
                                    ↓
Question → Embed → Search → Get top-K chunks
                                    ↓
                     LLM (question + chunks) → Answer + Sources
```

1. Documents are split into overlapping chunks
2. Each chunk is embedded and stored in ChromaDB
3. Questions are embedded and matched against chunks
4. Top-K relevant chunks are sent to the LLM as context
5. LLM generates an answer citing the sources

## Project Structure

```
rag-boilerplate/
├── app.py            # FastAPI application
├── .env.example      # Environment template
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── LICENSE           # MIT
```

## Requirements

- Python 3.10+
- An OpenAI-compatible API key
- ~100MB for ChromaDB (varies with documents)

## License

MIT — do whatever you want.
