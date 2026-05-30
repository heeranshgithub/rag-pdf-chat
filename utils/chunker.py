def chunk_text(text: str, size: int = 500, overlap: int = 100) -> list[str]:
    if overlap >= size:
        raise ValueError("overlap must be less than size")

    chunks = []
    start = 0

    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap

    return [c for c in chunks if c.strip()]
