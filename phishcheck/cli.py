import argparse
import numpy as np
from phishcheck.embedder import Embedder
from phishcheck.bank_loader import load_bank
from phishcheck.index import VectorIndex
from phishcheck.scorer import score_knn

def main():
    ap = argparse.ArgumentParser(description="PhishCheck (EmbeddingGemma + FAISS)")
    ap.add_argument("message", type=str, help="Message text to check")
    args = ap.parse_args()

    # load model 
    embedder = Embedder(model_name="google/embeddinggemma-300m")

    # Load bank
    rows = load_bank(path="bank/phishing_bank.json")
    texts = [r["text"] for r in rows]
    doc_embs = embedder.encode_doc(texts)

    #Build FAISS index
    index = VectorIndex(doc_embs.shape[1])
    index.add(doc_embs, rows)

    #encode query
    q = embedder.encode_query(args.message)
    #find k-nearest
    results = index.knn(q, k=3)

    # Score
    scored = score_knn(results)
    print(f"Risk score: {scored.risk_score}/100")
    print("Top matches:")
    for m in scored.matches:
        print(f"- {m.category}  sim={m.similarity:.2f}  label={m.label} -> {m.rationale}")

if __name__ == "__main__":
    main()
