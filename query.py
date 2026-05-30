import os
from dataclasses import dataclass

import faiss

from utils.embeddings import embed_query, get_model
from utils.llm import answer_with_context
from utils.vector_store import load_chunks, load_index, search


@dataclass
class RagState:
    index: faiss.IndexFlatL2
    chunks: list[str]
    k: int = 5


_state: RagState | None = None


def load_rag(k: int = 5) -> RagState:
    global _state
    if _state is None:
        _state = RagState(
            index=load_index(),
            chunks=load_chunks(),
            k=k,
        )
        get_model()
    return _state


def ask(question: str, k: int | None = None, state: RagState | None = None) -> str:
    rag = state or load_rag()
    top_k = k if k is not None else rag.k

    query_vec = embed_query(question)
    distances, indices = search(rag.index, query_vec, top_k)

    if os.environ.get("RAG_DEBUG") == "1":
        print(f"\n[debug] top-{top_k} retrieval:")
        for rank, (idx, dist) in enumerate(zip(indices[0], distances[0]), 1):
            preview = rag.chunks[idx][:80].replace("\n", " ") if idx >= 0 else ""
            print(f"  {rank}. idx={idx} dist={dist:.4f} | {preview}...")

    retrieved = [rag.chunks[i] for i in indices[0] if i >= 0]
    context = "\n\n---\n\n".join(retrieved)
    return answer_with_context(context, question)
