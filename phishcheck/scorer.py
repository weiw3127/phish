from dataclasses import dataclass
from typing import List, Dict, Tuple

@dataclass
class MatchExplanation:
    id: int
    similarity: float   # 0..1 (cosine)
    label: int          # 1=phish, 0=legit
    category: str
    rationale: str

@dataclass
class PhishResult:
    risk_score: int     # 0..100
    matches: List[MatchExplanation]

def score_knn(results: List[Tuple[Dict, float]]) -> PhishResult:
    if not results:
        return PhishResult(0, [])
    exps: List[MatchExplanation] = [
        MatchExplanation(
            id=row["id"],
            similarity=max(0.0, min(1.0, sim)),
            label=row.get("label", 1),
            category=row.get("category", "Unknown"),
            rationale=row.get("rationale", "")
        )
        for row, sim in results
    ]
    exps.sort(key=lambda m: m.similarity, reverse=True)
    top = exps[0]
    return PhishResult(int(round(top.similarity * 100)), exps)
