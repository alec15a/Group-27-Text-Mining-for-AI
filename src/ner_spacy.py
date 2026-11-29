"""NER system 1 (off-the-shelf): pretrained spaCy en_core_web_sm (trained on OntoNotes 5),
mapped to CoNLL labels (PER/ORG/LOC/MISC). Lab 1.3.

    python src/ner_spacy.py --dev    # CoNLL-2003 valid.txt
    python src/ner_spacy.py          # -> results/ner_spacy.csv
"""
import argparse

from seqeval.metrics import classification_report

from conll import read_conll
from common import DATA, write_results

# OntoNotes label -> CoNLL label; everything else (DATE, CARDINAL, MONEY, ...) becomes O
MAP = {"PERSON": "PER", "ORG": "ORG", "GPE": "LOC", "LOC": "LOC", "FAC": "LOC",
       "NORP": "MISC", "PRODUCT": "MISC", "EVENT": "MISC", "WORK_OF_ART": "MISC", "LANGUAGE": "MISC"}

_nlp = None


def fix_iob(tags):
    """An I- tag without a B-/I- of the same type before it becomes B- (keeps the IOB scheme valid)."""
    tags = list(tags)
    for i, tag in enumerate(tags):
        if tag.startswith("I-") and (i == 0 or tags[i - 1][2:] != tag[2:]):
            tags[i] = "B-" + tag[2:]
    return tags


def predict(tokens):
    global _nlp
    import spacy
    from spacy.tokens import Doc
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    doc = _nlp(Doc(_nlp.vocab, words=list(tokens)))      # keep the gold tokenisation
    tags = []
    for t in doc:
        label = MAP.get(t.ent_type_)
        tags.append("O" if label is None else f"{t.ent_iob_}-{label}")
    return fix_iob(tags)


def write_ner_results(system, predict_fn):
    """Predict every test sentence; one row per token: id = <sentence>-<token index>."""
    from load_test import load_ner_test
    test = load_ner_test()
    ids, pred, gold, sent, words = [], [], [], [], []
    for sid, tokens, tags in zip(test["id"], test["tokens"], test["ner_tags"]):
        p = predict_fn(tokens)
        ids += [f"{sid}-{i}" for i in range(len(tokens))]
        pred += p; gold += tags; sent += [sid] * len(tokens); words += tokens
    write_results("ner", system, ids, pred, gold, {"sentence": sent, "token": words})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    if ap.parse_args().dev:
        sents = read_conll(DATA / "CONLL2003/valid.txt")
        print(classification_report([[n for *_, n in s] for s in sents],
                                    [predict([w for w, *_ in s]) for s in sents], digits=3))
    else:
        write_ner_results("spacy", predict)
