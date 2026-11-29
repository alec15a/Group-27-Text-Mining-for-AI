"""Download the public training corpora into data/ (run in the tm-transformers env, which has `datasets`).

    conda run -n tm-transformers python data/download_data.py
CoNLL-2003 and the airline tweets come from the course repo (see data/README.md).
"""
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parent
for name, hf, cfg in [("tweeteval", "cardiffnlp/tweet_eval", "sentiment"), ("agnews", "fancyzhx/ag_news", None)]:
    d = load_dataset(hf, cfg)
    names = d["train"].features["label"].names
    (ROOT / name).mkdir(exist_ok=True)
    for split in d:
        df = d[split].to_pandas()
        df["label"] = df["label"].map(dict(enumerate(names)))
        df.to_csv(ROOT / name / f"{split}.csv", index=False)
        print(name, split, len(df))
