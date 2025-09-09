import faiss
import numpy as np
from typing import List, Dict, Any, Tuple

class VectorIndex:
    def __init__(self, dim: int):
        self.dim = dim
        # With normalized vectors, inner product equals cosine similarity
        self.index = faiss.IndexFlatIP(dim)
        self.rows: List[Dict[str, Any]] = []

    def add(self, embeddings: np.ndarray, rows: List[Dict[str, Any]]):
        assert embeddings.dtype == np.float32
        assert embeddings.ndim == 2 and embeddings.shape[1] == self.dim
        self.index.add(embeddings)
        self.rows.extend(rows)

    def knn(self, qvec: np.ndarray, k: int = 3) -> List[Tuple[Dict[str, Any], float]]:
        q = qvec.reshape(1, -1).astype("float32")
        D, I = self.index.search(q, k)
        out: List[Tuple[Dict[str, Any], float]] = []
        for rank, idx in enumerate(I[0]):
            if idx == -1:
                continue
            out.append((self.rows[idx], float(D[0][rank])))
        return out
