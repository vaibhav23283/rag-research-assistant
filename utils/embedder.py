from sentence_transformers import SentenceTransformer
import numpy as np

# Load model once at module level
# This avoids re-loading the model on every function call
MODEL_NAME = "all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_NAME)


def embed_chunks(chunks: list) -> tuple:
    """
    Convert chunk texts to embedding vectors.
    Returns: (embeddings array, chunks list with metadata)
    """
    texts = [chunk['chunk_text'] for chunk in chunks]

    print(f"Embedding {len(texts)} chunks...")
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    # Normalize for cosine similarity
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / norms

    return embeddings, chunks


def embed_query(query: str) -> np.ndarray:
    """Embed a single user question for similarity search."""
    vec = model.encode([query], convert_to_numpy=True)
    # Normalize to match stored embeddings
    vec = vec / np.linalg.norm(vec)
    return vec