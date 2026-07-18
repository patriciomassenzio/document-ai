from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.embeddings import cosine, embed_texts
from app.extract import chunk_text, extract_text
from app.rag import answer
from app.store import all_chunks, get_conn, save_document

app = FastAPI(
    title="Document Processing AI",
    version="1.0.0",
    description=(
        "Upload PDFs or text files, index them with embeddings, run semantic "
        "search and ask questions (RAG). Works without an API key in demo mode."
    ),
)


class SearchRequest(BaseModel):
    query: str = Field(min_length=2)
    top_k: int = Field(5, ge=1, le=20)
    document_id: int | None = None


class AskRequest(BaseModel):
    question: str = Field(min_length=5)
    top_k: int = Field(4, ge=1, le=10)


@app.get("/health", tags=["meta"])
def health():
    return {"status": "ok"}


@app.post("/documents", status_code=201, tags=["documents"])
async def upload_document(file: UploadFile):
    if not file.filename.lower().endswith((".pdf", ".txt", ".md")):
        raise HTTPException(415, "Only PDF, TXT or MD files are supported")
    text = extract_text(file.filename, await file.read())
    chunks = chunk_text(text)
    if not chunks:
        raise HTTPException(422, "No extractable text found in the file")
    vectors = embed_texts(chunks)
    conn = get_conn()
    doc_id = save_document(conn, file.filename, chunks, vectors)
    return {"document_id": doc_id, "filename": file.filename, "chunks_indexed": len(chunks)}


@app.get("/documents", tags=["documents"])
def list_documents():
    conn = get_conn()
    rows = conn.execute("SELECT * FROM documents ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]


def _retrieve(query: str, top_k: int, document_id=None) -> list[dict]:
    conn = get_conn()
    chunks = all_chunks(conn, document_id)
    if not chunks:
        return []
    qvec = embed_texts([query])[0]
    for c in chunks:
        c["score"] = round(cosine(qvec, c["vector"]), 4)
    chunks.sort(key=lambda c: c["score"], reverse=True)
    return chunks[:top_k]


@app.post("/search", tags=["search"])
def semantic_search(req: SearchRequest):
    results = _retrieve(req.query, req.top_k, req.document_id)
    return [
        {k: c[k] for k in ("document_id", "filename", "position", "text", "score")}
        for c in results
    ]


@app.post("/ask", tags=["search"])
def ask(req: AskRequest):
    contexts = _retrieve(req.question, req.top_k)
    return {
        "question": req.question,
        "answer": answer(req.question, contexts),
        "sources": [
            {"filename": c["filename"], "position": c["position"], "score": c["score"]}
            for c in contexts
        ],
    }
