"""Shared helpers: paths, training-data loaders and the results format."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def load_train(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, dev) DataFrames with columns text, label.

    name: 'tweeteval'  TweetEval sentiment (Barbieri et al. 2020), official train / validation split
          'airline'    airline tweets from Lab 3, 90/10 stratified split
          'agnews'     AG News topics (Zhang et al. 2015), official train / 10% of test as dev
          or a path to any CSV with columns text,label (e.g. data/topic_train.csv), 90/10 split
    """
    from sklearn.model_selection import train_test_split

    if name == "tweeteval":
        return (pd.read_csv(DATA / "tweeteval/train.csv"),
                pd.read_csv(DATA / "tweeteval/validation.csv"))
    if name == "agnews":
        test = pd.read_csv(DATA / "agnews/test.csv")
        return pd.read_csv(DATA / "agnews/train.csv"), test.sample(760, random_state=0)
    path = DATA / "airline/all.csv" if name == "airline" else Path(name)
    df = pd.read_csv(path).dropna(subset=["text", "label"])
    return train_test_split(df, test_size=0.1, stratify=df["label"], random_state=0)


def write_results(task: str, system: str, ids, predictions, gold, extra: dict | None = None) -> Path:
    """Write results/<task>_<system>.csv with columns id, prediction, gold (+ extra columns)."""
    RESULTS.mkdir(exist_ok=True)
    df = pd.DataFrame({"id": list(ids), "prediction": list(predictions), "gold": list(gold)})
    for k, v in (extra or {}).items():
        df[k] = list(v)
    path = RESULTS / f"{task}_{system}.csv"
    df.to_csv(path, index=False)
    print("wrote", path.relative_to(ROOT))
    return path
