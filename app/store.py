"""SQLite persistence for documents and chunk vectors."""
import sqlite3

import numpy as np

from app.config import settings


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(settings.db_path)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            num_chunks INTEGER NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            position INTEGER NOT NULL,
            text TEXT NOT NULL,
            embedding BLOB NOT NULL
        )"""
    )
    return conn


def save_document(conn, filename: str, chunks: list[str], vectors) -> int:
    cur = conn.execute(
        "INSERT INTO documents (filename, num_chunks) VALUES (?, ?)", (filename, len(chunks))
    )
    doc_id = cur.lastrowid
    conn.executemany(
        "INSERT INTO chunks (document_id, position, text, embedding) VALUES (?, ?, ?, ?)",
        [
            (doc_id, i, text, vec.astype(np.float32).tobytes())
            for i, (text, vec) in enumerate(zip(chunks, vectors))
        ],
    )
    conn.commit()
    return doc_id


def all_chunks(conn, document_id: int | None = None):
    sql = "SELECT c.id, c.document_id, c.position, c.text, c.embedding, d.filename FROM chunks c JOIN documents d ON d.id = c.document_id"
    params: tuple = ()
    if document_id is not None:
        sql += " WHERE c.document_id = ?"
        params = (document_id,)
    rows = conn.execute(sql, params).fetchall()
    return [
        {
            "id": r["id"],
            "document_id": r["document_id"],
            "position": r["position"],
            "text": r["text"],
            "filename": r["filename"],
            "vector": np.frombuffer(r["embedding"], dtype=np.float32),
        }
        for r in rows
    ]
