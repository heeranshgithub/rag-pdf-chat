import pickle
from pathlib import Path

import faiss
import numpy as np

STORAGE_DIR = Path(__file__).resolve().parent.parent / "storage"
DEFAULT_INDEX_PATH = STORAGE_DIR / "faiss.index"
DEFAULT_CHUNKS_PATH = STORAGE_DIR / "chunks.pkl"


def build_index(embeddings: np.ndarray) -> faiss.IndexFlatL2:
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index


def search(
    index: faiss.IndexFlatL2, query_vector: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    return index.search(query_vector, k)


def save_index(index: faiss.IndexFlatL2, path: Path | str = DEFAULT_INDEX_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))


def load_index(path: Path | str = DEFAULT_INDEX_PATH) -> faiss.IndexFlatL2:
    return faiss.read_index(str(path))


def save_chunks(chunks: list[str], path: Path | str = DEFAULT_CHUNKS_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(chunks, f)


def load_chunks(path: Path | str = DEFAULT_CHUNKS_PATH) -> list[str]:
    with open(path, "rb") as f:
        return pickle.load(f)


def cache_exists(
    index_path: Path | str = DEFAULT_INDEX_PATH,
    chunks_path: Path | str = DEFAULT_CHUNKS_PATH,
) -> bool:
    index_path = Path(index_path)
    chunks_path = Path(chunks_path)
    return (
        index_path.exists()
        and index_path.stat().st_size > 0
        and chunks_path.exists()
        and chunks_path.stat().st_size > 0
    )
