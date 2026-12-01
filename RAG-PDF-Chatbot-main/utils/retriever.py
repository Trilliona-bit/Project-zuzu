import numpy as np

def retrieve_chunks(index, query_embedding, chunks, k=3):
    """Retrieve up to k most similar text chunks from the FAISS index."""
    if not chunks or index.ntotal == 0 or k <= 0:
        return []

    top_k = min(k, len(chunks), index.ntotal)
    query_vec = np.array([query_embedding]).astype("float32")
    _, indices = index.search(query_vec, top_k)
    return [chunks[i] for i in indices[0] if 0 <= i < len(chunks)]
    