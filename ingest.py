import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from utils.chunker import chunk_text
from utils.embeddings import embed_texts
from utils.pdf_loader import load_pdf
from utils.vector_store import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_INDEX_PATH,
    build_index,
    cache_exists,
    save_chunks,
    save_index,
)

DEFAULT_PDF = "offer_letter.pdf"


def resolve_pdf_path(cli_path: str | None) -> Path:
    if cli_path:
        return Path(cli_path)
    env_path = os.environ.get("PDF_PATH")
    if env_path:
        return Path(env_path)
    return Path(DEFAULT_PDF)


def ingest(pdf_path: Path, force: bool = False) -> None:
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if not force and cache_exists():
        print("Index already exists. Use --force to rebuild.")
        return

    print(f"Loading PDF: {pdf_path}")
    text = load_pdf(str(pdf_path))
    print(f"Extracted {len(text)} characters")

    chunks = chunk_text(text)
    print(f"Created {len(chunks)} chunks")

    print("Embedding chunks (first run downloads the model)...")
    embeddings = embed_texts(chunks)
    print(f"Embedding dimension: {embeddings.shape[1]}")

    index = build_index(embeddings)
    save_chunks(chunks)
    save_index(index)
    print(f"Saved chunks to {DEFAULT_CHUNKS_PATH}")
    print(f"Saved index to {DEFAULT_INDEX_PATH}")
    print("Ingest complete.")


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Ingest a PDF into the vector store")
    parser.add_argument("--pdf", help="Path to PDF file")
    parser.add_argument(
        "--force", action="store_true", help="Rebuild index even if cache exists"
    )
    args = parser.parse_args()

    pdf_path = resolve_pdf_path(args.pdf)
    ingest(pdf_path, force=args.force)


if __name__ == "__main__":
    main()
