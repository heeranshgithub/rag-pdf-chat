import numpy as np
from sentence_transformers import SentenceTransformer

_model: SentenceTransformer | None = None
MODEL_NAME = "all-MiniLM-L6-v2"


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_texts(texts: list[str]) -> np.ndarray:
    model = get_model()
    embeddings = model.encode(texts, show_progress_bar=len(texts) > 50)
    return np.array(embeddings, dtype=np.float32)


def embed_query(question: str) -> np.ndarray:
    model = get_model()
    embedding = model.encode([question])
    return np.array(embedding, dtype=np.float32)
