"""Evaluate every results/<task>_<system>.csv file (columns: id, prediction, gold)."""
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report

RESULTS = Path(__file__).resolve().parent.parent / "results"

for path in sorted(RESULTS.glob("*.csv")):
    df = pd.read_csv(path)
    print(f"===== {path.stem} =====")
    print(classification_report(df["gold"], df["prediction"], digits=3, zero_division=0))
