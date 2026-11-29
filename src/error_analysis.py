"""Error analysis tables for the poster (Step 5 of the guide).

For each task it writes results/errors_<task>.csv: one row per test item with the gold label,
every system's prediction and how many systems got it wrong, sorted so the items all systems
miss come first. It also prints: agreement between systems (where A wins and B loses),
accuracy by utterance length, and for sentiment the VADER compound score.

    python src/error_analysis.py
"""
import itertools

import pandas as pd

from common import RESULTS


def load(task):
    systems = {}
    for path in sorted(RESULTS.glob(f"{task}_*.csv")):
        systems[path.stem.split("_", 1)[1]] = pd.read_csv(path, keep_default_na=False, dtype=str)
    return systems


def utterance_task(task):
    systems = load(task)
    if not systems:
        return
    base = next(iter(systems.values()))
    table = base[["id", "gold"] + (["text"] if "text" in base else [])].copy()
    for name, df in systems.items():
        table[name] = df["prediction"].values
    if "vader" in systems and "compound" in systems["vader"]:
        table["vader_compound"] = systems["vader"]["compound"].values
    names = list(systems)
    table["n_wrong"] = sum((table[n] != table["gold"]).astype(int) for n in names)
    table = table.sort_values("n_wrong", ascending=False)
    table.to_csv(RESULTS / f"errors_{task}.csv", index=False)

    print(f"\n######## {task.upper()} ({len(table)} items, systems: {', '.join(names)})")
    print("wrong for all systems:", (table["n_wrong"] == len(names)).sum(),
          "| right for all:", (table["n_wrong"] == 0).sum())
    for a, b in itertools.combinations(names, 2):
        ra, rb = table[a] == table["gold"], table[b] == table["gold"]
        print(f"  {a} right & {b} wrong: {(ra & ~rb).sum():3d} | {b} right & {a} wrong: {(rb & ~ra).sum():3d}")
    if "text" in table:
        length = table["text"].str.split().str.len()
        bins = pd.cut(length, [0, 5, 10, 20, 40, 10_000], labels=["1-5", "6-10", "11-20", "21-40", ">40"])
        acc = pd.DataFrame({n: (table[n] == table["gold"]) for n in names}).groupby(bins, observed=True).mean()
        acc.insert(0, "n", bins.value_counts())
        print("\naccuracy by utterance length (words):\n" + acc.round(2).to_string())
    print("\nconfusions per system (gold -> predicted, count):")
    for n in names:
        wrong = table[table[n] != table["gold"]]
        pairs = (wrong["gold"] + " -> " + wrong[n]).value_counts().head(5)
        print(f"  {n}: " + "; ".join(f"{k} ({v})" for k, v in pairs.items()))
    cols = ["gold"] + names + (["text"] if "text" in table else [])
    print("\nitems most systems get wrong:\n" + table[cols].head(10).to_string(index=False, max_colwidth=90))


def ner():
    systems = load("ner")
    if not systems:
        return
    from seqeval.metrics.sequence_labeling import get_entities
    print("\n######## NER entity errors")
    rows = []
    for name, df in systems.items():
        for sid, g in df.groupby("sentence", sort=False):
            toks = g["token"].tolist()
            gold = {(t, s, e) for t, s, e in get_entities(g["gold"].tolist())}
            pred = {(t, s, e) for t, s, e in get_entities(g["prediction"].tolist())}
            for t, s, e in gold | pred:
                span = " ".join(toks[s:e + 1])
                if (t, s, e) in gold and (t, s, e) in pred:
                    kind = "correct"
                elif (t, s, e) in gold:
                    same = [p for p in pred if not (p[2] < s or p[1] > e)]
                    kind = ("boundary" if any(p[0] == t for p in same) else "type " + "/".join(p[0] for p in same)) if same else "missed"
                else:
                    overlap = [x for x in gold if not (x[2] < s or x[1] > e)]
                    if overlap:
                        continue  # already counted from the gold side
                    kind = "spurious"
                pred_type = t if (t, s, e) in pred else (kind[5:] if kind.startswith("type") else t if kind == "boundary" else "-")
                rows.append({"system": name, "sentence": sid, "entity": span, "gold": t if (t, s, e) in gold else "-",
                             "pred": pred_type, "kind": kind.split()[0],
                             "sentence_text": " ".join(toks)})
    err = pd.DataFrame(rows)
    err.to_csv(RESULTS / "errors_ner.csv", index=False)
    summary = err.pivot_table(index="system", columns="kind", aggfunc="size", fill_value=0)
    print(summary.to_string())
    for name in systems:
        e = err[(err.system == name) & (err.kind != "correct")].head(8)
        print(f"\n{name} examples:\n" + e[["entity", "gold", "pred", "kind"]].to_string(index=False))


if __name__ == "__main__":
    ner()
    utterance_task("sentiment")
    utterance_task("topic")
