# Document Processing AI

Upload documents (PDF / TXT / MD), index them with **embeddings**, and run **semantic search** and **question answering (RAG)** over their content through a REST API.

Built with **FastAPI · OpenAI embeddings · NumPy · SQLite**.

## Features

- 📄 **PDF & text ingestion** — extraction with `pypdf`, word-based chunking with overlap.
- 🔎 **Semantic search** — cosine similarity over normalized embedding vectors.
- 💬 **Ask your documents (RAG)** — retrieves the most relevant chunks and generates a grounded answer with sources.
- 🧪 **Demo mode** — without an API key it uses deterministic feature-hashing vectors, so the whole pipeline (upload → index → search → ask) runs offline. Add `OPENAI_API_KEY` for production-quality embeddings.
- 🐳 **Dockerized**, zero external services: vectors live in SQLite as BLOBs.

## Quickstart

```bash
git clone <this-repo> && cd document-ai
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload
```

Open **http://localhost:8000/docs** and try it:

```bash
curl -F "file=@sample_docs/company_policies.txt" http://localhost:8000/documents
curl -X POST http://localhost:8000/search -H "Content-Type: application/json" \
  -d '{"query": "how many days for a refund?"}'
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "What is the refund policy?"}'
```

## API

| Method | Endpoint | Description |
|---|---|---|
| POST | `/documents` | Upload + index a PDF/TXT/MD |
| GET | `/documents` | List indexed documents |
| POST | `/search` | Semantic search (`query`, `top_k`, optional `document_id`) |
| POST | `/ask` | RAG answer with cited sources |

## Tests

```bash
pytest -v
```

## Architecture notes

- `embeddings.py` hides the provider: OpenAI in production, feature-hashing locally — the rest of the code never knows the difference.
- Chunking is word-based (300 words, 50 overlap) to keep context windows coherent across page breaks.
- For large corpora, swap the brute-force cosine scan for a vector index (FAISS/pgvector) — isolated in `_retrieve()`.

## License

MIT © Patricio Massenzio
