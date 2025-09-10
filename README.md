# PhishCheck

PhishCheck is a prototype phishing-detection tool that I built to test the newly released  **Google’s EmbeddingGemma** model with **FAISS vector search**.
It lets you compare incoming messages against a bank of phishing/legitimate examples and produces a **risk score** with nearest-neighbor explanations.

---

## Features

* **EmbeddingGemma** for semantic embeddings of text.
* **FAISS** backend for scalable similarity search.
* CLI interface for quick testing.

---

## Project Structure

```
phishcheck/
│── bank_loader.py     # Load phishing bank JSON
│── cli.py             # Command-line entrypoint
│── embedder.py        # SentenceTransformer wrapper for EmbeddingGemma
│── index.py           # FAISS index wrapper (add/search)
│── scorer.py          # Convert KNN results → risk score
│── bank/
│    └── phishing_bank.json   # Example data (phishing & legitimate)
```

---

## Usage

Run PhishCheck from the command line:

```bash
python phishcheck/cli.py "Your bank account will be locked in 24 hours. Verify your identity now."
```

Sample output:

```
Risk score: 87/100
Top matches:
- Payment Scam  sim=0.88  label=1  → Pressure to pay with vague details
- Urgency/Threat  sim=0.82  label=1  → Urgent lockout threat + link to non-bank domain
- Legitimate  sim=0.31  label=0  → Neutral language, references official app
```
