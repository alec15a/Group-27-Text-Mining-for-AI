"""Build data/topic_train.csv (columns text,label) for the supervised topic classifiers.

Run this once the test set's topic labels are known. Fill SOURCES with, for every test label,
one or more labelled corpora whose texts look like the test utterances (Step 4 of the guide).
Each source is (csv path, text column, filter column, filter value or None). Long texts are
split into sentences of 5-40 words so that training items are about as long as utterances
(otherwise the classifier can learn text length instead of topic).

Example for labels book / movie / sports (the labels of earlier years):
    "sports": [("data/agnews/train.csv", "text", "label", "Sports")],
    "movie":  [("data/rotten_tomatoes.csv", "text", None, None)],      # Pang & Lee 2005 sentences
    "book":   [("data/book_reviews.csv", "text", None, None)],         # e.g. Amazon book reviews (Canvas)

    python data/build_topic_train.py
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PER_LABEL = 3000          # balanced classes
SOURCES: dict[str, list[tuple]] = {
    # "label": [(path, text_col, filter_col, filter_value), ...],
}


def sentences(text):
    for s in re.split(r"(?<=[.!?])\s+", str(text)):
        if 5 <= len(s.split()) <= 40:
            yield s.strip()


rows = []
for label, sources in SOURCES.items():
    texts = []
    for path, col, fcol, fval in sources:
        df = pd.read_csv(ROOT / path)
        if fcol:
            df = df[df[fcol] == fval]
        texts += [s for t in df[col] for s in sentences(t)]
    texts = pd.Series(texts).drop_duplicates().sample(frac=1, random_state=0)[:PER_LABEL]
    rows += [{"text": t, "label": label} for t in texts]
    print(label, len(texts))

if not rows:
    raise SystemExit("SOURCES is empty: fill it in for the test set's topic labels")
pd.DataFrame(rows).to_csv(ROOT / "data/topic_train.csv", index=False)
print("wrote data/topic_train.csv")
