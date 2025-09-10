import argparse
import numpy as np
from phishcheck.embedder import Embedder
from phishcheck.bank_loader import load_bank
from phishcheck.index import VectorIndex
from phishcheck.scorer import score_knn

def main():
    ap = argparse.ArgumentParser(description="PhishCheck (EmbeddingGemma + FAISS)")
    ap.add_argument("message", type=str, help="Message text to check")
    ap.add_argument("--bank", type=str, default="bank/phishing_bank.json", help="Path to example bank JSON")
    ap.add_argument("--k", type=int, default=3, help="Top-K neighbors")
    ap.add_argument("--device", type=str, default=None, help='"cpu" or "cuda" (default: auto)')
    args = ap.parse_args()

    # load model 
    embedder = Embedder(model_name="google/embeddinggemma-300m")

    # Load bank
    rows = load_bank(args.bank)
    texts = [r["text"] for r in rows]
    doc_embs = embedder.encode_doc(texts)

    #Build FAISS index
    index = VectorIndex(doc_embs.shape[1])
    index.add(doc_embs, rows)

    #encode query
    q = embedder.encode_query(args.message)
    #find k-nearest
    results = index.knn(q, k=args.k)

    # Score
    scored = score_knn(results)
    print(f"Risk score: {scored.risk_score}/100")
    print("Top matches:")
    for m in scored.matches:
        print(f"- {m.category}  sim={m.similarity:.2f}  label={m.label} -> {m.rationale}")

if __name__ == "__main__":
    main()
