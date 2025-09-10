from sentence_transformers import SentenceTransformer
import numpy as np

class Embedder:
    def __init__(self, model_name: str = "google/embeddinggemma-300m"):
        self.model = SentenceTransformer(model_name)

    @property
    def encode_query(self, text: str) -> np.ndarray:
        return self.model.encode_query(text, normalize_embeddings=True)

    def encode_doc(self, texts: list[str]) -> np.ndarray:
        return self.model.encode_document(texts, normalize_embeddings=True)
