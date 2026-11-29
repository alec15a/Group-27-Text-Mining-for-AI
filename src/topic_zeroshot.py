"""Topic system 2 (no training data): zero-shot classification with an NLI model
(facebook/bart-large-mnli; Yin et al. 2019). Each label is turned into the hypothesis
"This text is about <label>." and the label whose hypothesis is most entailed wins.
It needs only the label names, so it works for whatever topics the test set uses.

    conda run -n tm-transformers python src/topic_zeroshot.py --dev agnews
    conda run -n tm-transformers python src/topic_zeroshot.py             # -> results/topic_zeroshot.csv
"""
import argparse

from sklearn.metrics import classification_report
from transformers import pipeline

from common import load_train, write_results

MODEL = "facebook/bart-large-mnli"
TEMPLATE = "This text is about {}."
# label as it appears in the data -> words given to the model
DESCRIPTION = {"sci/tech": "science and technology", "world": "world politics"}


def predict(texts, labels):
    clf = pipeline("zero-shot-classification", model=MODEL)
    names = [DESCRIPTION.get(l, l) for l in labels]
    back = dict(zip(names, labels))
    out = clf(list(texts), candidate_labels=names, hypothesis_template=TEMPLATE, batch_size=8)
    return [back[r["labels"][0]] for r in out]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev")
    args = ap.parse_args()
    if args.dev:
        _, dev = load_train(args.dev)
        dev = dev.sample(200, random_state=0)
        gold = dev["label"].str.lower()
        print(classification_report(gold, predict(dev["text"], sorted(gold.unique())), digits=3))
    else:
        from load_test import load_utterance_test
        test = load_utterance_test()
        write_results("topic", "zeroshot", test["id"], predict(test["text"], sorted(test["topic"].unique())),
                      test["topic"], {"text": test["text"]})
