import json
from pathlib import Path
from typing import List, Dict, Any

def load_bank(path: str | Path = "bank/phishing_bank.json") -> List[Dict[str, Any]]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)
