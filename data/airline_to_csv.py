"""Convert the Lab 3 airline tweets (one .txt per tweet in negative/neutral/positive folders) to data/airline/all.csv.

    python data/airline_to_csv.py <path to ba-text-mining>/lab_sessions/lab3/airlinetweets/airlinetweets
(unzip lab3/airlinetweets.zip first)
"""
import sys
from pathlib import Path

import pandas as pd

root = Path(sys.argv[1])
rows = [{"text": f.read_text(encoding="utf-8", errors="ignore").strip(), "label": lab}
        for lab in ["negative", "neutral", "positive"] for f in sorted((root / lab).glob("*.txt"))]
out = Path(__file__).resolve().parent / "airline"
out.mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv(out / "all.csv", index=False)
print(len(rows), "tweets ->", out / "all.csv")
