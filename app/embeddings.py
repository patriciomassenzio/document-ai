"""Embeddings: OpenAI when a key is set, deterministic local vectors otherwise.

The local fallback builds a bag-of-words vector hashed into a fixed number of
buckets (feature hashing). It is not as good as a real embedding model, but it
is deterministic, dependency-free, and good enough to demo semantic-ish search.
"""
import hashlib
import math
import re

import numpy as np

from app.config import settings

DIM = 512


def _local_embed(text: str) -> np.ndarray:
    vec = np.zeros(DIM, dtype=np.float32)
    for token in re.findall(r"[a-záéíóúñü]+", text.lower()):
        bucket = int(hashlib.md5(token.encode()).hexdigest(), 16) % DIM
        vec[bucket] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec


def embed_texts(texts: list[str]) -> list[np.ndarray]:
    if not settings.openai_api_key:
        return [_local_embed(t) for t in texts]

    from openai import OpenAI

    client = OpenAI(api_key=settings.openai_api_key)
    resp = client.embeddings.create(model=settings.embedding_model, input=texts)
    out = []
    for item in resp.data:
        v = np.array(item.embedding, dtype=np.float32)
        out.append(v / np.linalg.norm(v))
    return out


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))
