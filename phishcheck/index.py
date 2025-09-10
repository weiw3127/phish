import faiss
import numpy as np
from typing import List, Dict, Any, Tuple

class VectorIndex:
    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.rows: List[Dict[str, Any]] = []

    def add(self, embeddings: np.ndarray, rows: List[Dict[str, Any]]):
        self.index.add(embeddings)
        self.rows.extend(rows)

    def knn(self, qvec: np.ndarray, k: int = 3) -> List[Tuple[Dict[str, Any], float]]:
        q = qvec.reshape(1, -1).astype("float32")
        S, I = self.index.search(q, k)
        '''
        S = [[0.92, 0.88, 0.75]] similarity score
        I = [[7, 2, 5]]
        '''
        out: List[Tuple[Dict[str, Any], float]] = []
        for rank, idx in enumerate(I[0]):
            if idx == -1:
                continue
            out.append((self.rows[idx], float(S[0][rank])))
        return out
