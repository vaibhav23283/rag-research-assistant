import faiss
import numpy as np
import pickle
import os

INDEX_PATH    = "data/processed/faiss.index"
METADATA_PATH = "data/processed/metadata.pkl"


def build_index(embeddings: np.ndarray, chunks: list) -> tuple:
    """
    Build FAISS index from embeddings.
    IndexFlatIP = Inner Product (cosine similarity with normalized vectors)
    """
    dimension = embeddings.shape[1]  # 384 for all-MiniLM-L6-v2
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings.astype(np.float32))

    print(f"FAISS index built: {index.ntotal} vectors, dim={dimension}")

    # Save to disk for reuse
    os.makedirs("data/processed", exist_ok=True)
    faiss.write_index(index, INDEX_PATH)
    with open(METADATA_PATH, 'wb') as f:
        pickle.dump(chunks, f)

    return index, chunks


def load_index() -> tuple:
    """Load previously saved index from disk."""
    if not os.path.exists(INDEX_PATH):
        raise FileNotFoundError("No index found. Upload and process PDFs first.")

    index = faiss.read_index(INDEX_PATH)
    with open(METADATA_PATH, 'rb') as f:
        chunks = pickle.load(f)

    return index, chunks


def search(index, query_vec: np.ndarray,
           chunks: list, top_k: int = 5) -> list:
    """
    Find top_k most similar chunks to the query.
    Returns chunks with similarity scores added.
    """
    distances, indices = index.search(
        query_vec.astype(np.float32), top_k
    )

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx == -1:  # FAISS returns -1 for empty slots
            continue
        result = chunks[idx].copy()
        result['score'] = float(dist)
        results.append(result)

    return results