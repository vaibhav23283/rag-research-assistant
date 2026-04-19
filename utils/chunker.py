def chunk_text(text: str, chunk_size: int = 800,
               overlap: int = 150) -> list:
    """
    Split text into overlapping chunks.
    chunk_size: target characters per chunk
    overlap: characters shared between adjacent chunks
    """
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        # Avoid splitting in the middle of a word
        if end < len(text):
            last_space = chunk.rfind(' ')
            if last_space != -1:
                end = start + last_space
                chunk = text[start:end]

        if chunk.strip():  # skip whitespace-only chunks
            chunks.append(chunk.strip())

        start = end - overlap  # move back by overlap for next chunk

    return chunks


def chunk_pages(pages: list, chunk_size: int = 800,
                overlap: int = 150) -> list:
    """
    Chunk all pages and preserve metadata.
    Returns list of: {chunk_text, source, page_num, chunk_id}
    """
    all_chunks = []
    chunk_id = 0

    for page in pages:
        text_chunks = chunk_text(page['text'], chunk_size, overlap)

        for chunk in text_chunks:
            all_chunks.append({
                'chunk_text': chunk,
                'source':     page['source'],
                'page_num':   page['page_num'],
                'chunk_id':   chunk_id
            })
            chunk_id += 1

    print(f"Created {len(all_chunks)} chunks from {len(pages)} pages")
    return all_chunks