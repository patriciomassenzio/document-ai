"""Answer generation over retrieved chunks (RAG)."""
from app.config import settings


def _extractive_answer(question: str, contexts: list[dict]) -> str:
    """Demo mode: return the most relevant passages verbatim."""
    top = contexts[:2]
    passages = "\n\n".join(f'From "{c["filename"]}": {c["text"][:400]}' for c in top)
    return (
        "Demo mode (no OpenAI key). Most relevant passages found:\n\n" + passages
    )


def answer(question: str, contexts: list[dict]) -> str:
    if not contexts:
        return "No indexed documents matched the question."
    if not settings.openai_api_key:
        return _extractive_answer(question, contexts)

    from openai import OpenAI

    client = OpenAI(api_key=settings.openai_api_key)
    context_block = "\n\n---\n\n".join(
        f'[{c["filename"]} #{c["position"]}]\n{c["text"]}' for c in contexts
    )
    resp = client.chat.completions.create(
        model=settings.chat_model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer using ONLY the provided context. Cite the source file. "
                    "If the context is insufficient, say so."
                ),
            },
            {"role": "user", "content": f"Context:\n{context_block}\n\nQuestion: {question}"},
        ],
        temperature=0,
    )
    return resp.choices[0].message.content.strip()
