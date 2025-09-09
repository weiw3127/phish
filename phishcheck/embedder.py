from sentence_transformers import SentenceTransformer
import numpy as np

class Embedder:
    """
    EmbeddingGemma 300M via Sentence Transformers.

    Notes:
    - Default embedding dim = 768 (MRL allows truncation;
      if you truncate, re-normalize before indexing).
    - Uses encode_query / encode_document APIs recommended by the model card.
    """
    def __init__(self, model_name: str = "google/embeddinggemma-300m", device: str | None = None):
        # SentenceTransformer auto-picks CUDA if available; you can override with device="cpu"/"cuda"
        self.model = SentenceTransformer(model_name, device=device or None)

    @property
    def dim(self) -> int:
        # Probe with a short string
        vec = self.encode_doc(["hi"])[0]
        return vec.shape[0]

    def encode_query(self, text: str) -> np.ndarray:
        # EmbeddingGemma supports query/document-specific prompts internally
        v = self.model.encode_query(text, normalize_embeddings=True)  # returns np.ndarray float32
        return v

    def encode_doc(self, texts: list[str]) -> np.ndarray:
        v = self.model.encode_document(texts, normalize_embeddings=True)
        return v
