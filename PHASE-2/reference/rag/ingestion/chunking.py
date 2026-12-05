def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    text = text.strip()
    if not text:
        return []

    chunks = []
    value = ""
    for ch in text:
        value += ch
        if len(value) == chunk_size:
            chunks.append(value)
            value = value[-overlap:]
    if value:
        chunks.append(value)
    return chunks
