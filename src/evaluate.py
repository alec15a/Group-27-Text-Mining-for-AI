"""Score every results/<task>_<system>.csv (columns id, prediction, gold) and add a majority baseline.

Writes results/scores.csv (one row per task + system, the table for the poster),
results/report_<task>_<system>.txt (full per-class reports) and
results/confusion_<task>_<system>.png.

    python src/evaluate.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from seqeval.metrics import classification_report as entity_report, f1_score as entity_f1
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, precision_recall_fscore_support

from common import RESULTS


def score(task, system, gold, pred, df=None):
    labels = sorted(set(gold) - {"O"}) if task == "ner" else sorted(set(gold))
    p, r, f, _ = precision_recall_fscore_support(gold, pred, labels=labels, average="macro", zero_division=0)
    row = {"task": task, "system": system, "n": len(gold), "macro_P": p, "macro_R": r, "macro_F1": f,
           "accuracy": (pd.Series(gold).values == pd.Series(pred).values).mean()}
    text = classification_report(gold, pred, labels=labels, digits=3, zero_division=0)
    if task == "ner" and df is not None:   # entity level: type and both boundaries must be right
        g = df.groupby("sentence", sort=False)
        gs, ps = g["gold"].apply(list).tolist(), g["prediction"].apply(list).tolist()
        row["entity_macro_F1"] = entity_f1(gs, ps, average="macro")
        row["entity_micro_F1"] = entity_f1(gs, ps, average="micro")
        text = "ENTITY LEVEL (seqeval)\n" + entity_report(gs, ps, digits=3) + "\nTOKEN LEVEL (entity labels only)\n" + text
    (RESULTS / f"report_{task}_{system}.txt").write_text(text)
    return row, text


def confusion(task, system, gold, pred):
    labels = sorted(set(gold) | set(pred))
    fig, ax = plt.subplots(figsize=(1.0 + 0.8 * len(labels), 0.8 + 0.8 * len(labels)))
    ConfusionMatrixDisplay.from_predictions(gold, pred, labels=labels, ax=ax, colorbar=False, cmap="Blues",
                                            xticks_rotation=45)
    ax.set_title(f"{task}: {system}")
    fig.tight_layout()
    fig.savefig(RESULTS / f"confusion_{task}_{system}.png", dpi=150)
    plt.close(fig)


rows = []
for path in sorted(RESULTS.glob("*_*.csv")):
    task, system = path.stem.split("_", 1)
    if task not in {"ner", "sentiment", "topic"}:
        continue
    df = pd.read_csv(path, keep_default_na=False, dtype=str)
    gold, pred = df["gold"].tolist(), df["prediction"].tolist()
    row, text = score(task, system, gold, pred, df)
    rows.append(row)
    print(f"===== {task} / {system} =====\n{text}")
    confusion(task, system, gold, pred)
    if task != "ner" and not any(r["task"] == task and r["system"] == "majority" for r in rows):
        majority = pd.Series(gold).mode()[0]
        rows.append(score(task, "majority", gold, [majority] * len(gold))[0] | {"note": f"always '{majority}'"})

table = pd.DataFrame(rows).sort_values(["task", "macro_F1"], ascending=[True, False])
table.to_csv(RESULTS / "scores.csv", index=False, float_format="%.3f")
print("\n===== SUMMARY (results/scores.csv) =====")
print(table.to_string(index=False, float_format="%.3f"))
