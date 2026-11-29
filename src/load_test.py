"""Load the project test set.

Put the released files in data/test/ (or set the environment variable TEST_DIR).
The Canvas brief says the NERC test set "is annotated in CoNLL format"; sentiment and topic are
per utterance. The loader accepts:

  NER file:  CoNLL (one token per line, tag in the last column, blank line between sentences)
             or a TSV with a header (sentence id, token id, token, IOB tag), as in earlier years.
             It is recognised by 'ner'/'conll' in its name or by IOB tags in its last column.
  utterance file (the other .tsv/.csv): utterance id, text, sentiment, topic (columns matched loosely)

If the released format is different, only this file needs to change. tests/mock/ holds a
small mock test set in this format to check that the whole pipeline runs.

    python src/load_test.py          # prints the statistics for the poster's data section
"""
import os
from pathlib import Path

import pandas as pd

from common import DATA

TEST_DIR = Path(os.environ.get("TEST_DIR", DATA / "test"))


def _read(path: Path) -> pd.DataFrame:
    sep = "\t" if path.suffix in {".tsv", ".txt", ".conll"} else ","
    df = pd.read_csv(path, sep=sep, quoting=3, keep_default_na=False, dtype=str)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def _col(df: pd.DataFrame, *keys: str, skip_id: bool = False) -> str:
    cols = [c for c in df.columns if not (skip_id and c.endswith("id"))]
    for key in keys:
        if key in cols:
            return key
    for key in keys:
        for c in cols:
            if key in c:
                return c
    raise KeyError(f"no column like {keys} in {list(df.columns)}")


def _looks_conll(path: Path) -> bool:
    lines = [l.split() for l in path.read_text(encoding="utf-8", errors="ignore").splitlines()[:200] if l.strip()]
    tags = [l[-1] for l in lines[1:] if len(l) >= 2]
    return bool(tags) and sum(t == "O" or t[:2] in {"B-", "I-"} for t in tags) / len(tags) > 0.9


def _files():
    files = sorted(p for p in TEST_DIR.glob("*") if p.suffix in {".tsv", ".csv", ".txt", ".conll", ".iob"})
    if not files:
        raise FileNotFoundError(f"no test files in {TEST_DIR}: download them from Canvas into data/test/")
    ner = [p for p in files if any(k in p.name.lower() for k in ("ner", "conll")) or _looks_conll(p)]
    other = [p for p in files if p not in ner]
    return ner, other


def load_ner_test() -> pd.DataFrame:
    """One row per sentence: id, tokens (list), ner_tags (list of IOB tags)."""
    ner, _ = _files()
    first = ner[0].read_text(encoding="utf-8", errors="ignore").splitlines()[0].lower()
    if not any(k in first for k in ("token", "word")):       # plain CoNLL, no header
        return _read_conll(ner[0])
    df = _read(ner[0])
    sid, tok, tag = _col(df, "sent"), _col(df, "token", "word", skip_id=True), _col(df, "ner", "tag", "label")
    if "token_id" in df.columns:
        df = df.sort_values([sid, "token_id"], key=lambda s: pd.to_numeric(s, errors="coerce"), kind="stable")
    df[tag] = df[tag].replace({"": "O"})
    g = df.groupby(sid, sort=False)
    return pd.DataFrame({"id": list(g.groups), "tokens": g[tok].apply(list).values,
                         "ner_tags": g[tag].apply(list).values})


def _read_conll(path: Path) -> pd.DataFrame:
    ids, toks, tags, cur_t, cur_g = [], [], [], [], []
    def flush():
        if cur_t:
            ids.append(len(ids) + 1); toks.append(cur_t.copy()); tags.append(cur_g.copy())
            cur_t.clear(); cur_g.clear()
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t") if "\t" in line else line.split()
        if not line.strip() or parts[0].startswith("-DOCSTART-"):
            flush(); continue
        cur_t.append(parts[0]); cur_g.append(parts[-1] if len(parts) > 1 else "O")
    flush()
    return pd.DataFrame({"id": ids, "tokens": toks, "ner_tags": tags})


def load_utterance_test() -> pd.DataFrame:
    """One row per utterance: id, text, sentiment, topic (lower-cased labels)."""
    _, other = _files()
    df = _read(other[0])
    out = pd.DataFrame({"id": df[_col(df, "id")], "text": df[_col(df, "sentence", "text", "utterance", skip_id=True)]})
    for task in ("sentiment", "topic"):
        out[task] = df[_col(df, task)].str.strip().str.lower()
    return out


def print_statistics() -> None:
    utt = load_utterance_test()
    print("UTTERANCES:", len(utt), "| words:", utt["text"].str.split().str.len().sum())
    print("mean words per utterance: %.1f" % utt["text"].str.split().str.len().mean())
    for task in ("sentiment", "topic"):
        print(f"\n{task}:\n{utt[task].value_counts().to_string()}")
    print("\nsentiment x topic:\n", pd.crosstab(utt["sentiment"], utt["topic"]))
    ner = load_ner_test()
    tags = ner["ner_tags"].explode()
    print("\nNER SENTENCES:", len(ner), "| tokens:", len(tags))
    print(tags.value_counts().to_string())
    ents = tags[tags.str.startswith("B-")].str[2:]
    print("\nentities per type:\n" + ents.value_counts().to_string())


if __name__ == "__main__":
    print_statistics()
