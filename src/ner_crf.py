"""NER system 2 (supervised): CRF (sklearn-crfsuite, Lab 4a.2) trained on CoNLL-2003 train.txt
with word, word-shape, POS and +-1 context features (Lab 4 error analysis: context and shape were missing).

The test set has no POS tags, so POS is predicted with spaCy for both training and test sentences
(--gold-pos uses CoNLL's own POS column instead; only possible on CoNLL data).

    python src/ner_crf.py --dev      # train on train.txt, score on valid.txt
    python src/ner_crf.py            # -> results/ner_crf.csv
"""
import argparse
import pickle

import sklearn_crfsuite
from seqeval.metrics import classification_report

from common import DATA
from conll import read_conll
from ner_spacy import fix_iob, write_ner_results

MODEL_FILE = DATA / "crf_model.pkl"
_tagger = None


def spacy_pos(tokens):
    global _tagger
    import spacy
    from spacy.tokens import Doc
    if _tagger is None:
        _tagger = spacy.load("en_core_web_sm", disable=["ner", "parser", "lemmatizer"])
    return [t.tag_ for t in _tagger(Doc(_tagger.vocab, words=list(tokens)))]


def shape(w):
    return "".join("X" if c.isupper() else "x" if c.islower() else "d" if c.isdigit() else c for c in w)[:6]


def word_features(words, pos, i):
    w = words[i]
    f = {"bias": 1.0, "lower": w.lower(), "suffix3": w[-3:], "prefix3": w[:3], "shape": shape(w),
         "is_title": w.istitle(), "is_upper": w.isupper(), "has_digit": any(c.isdigit() for c in w),
         "pos": pos[i]}
    for off in (-1, 1):
        j = i + off
        if 0 <= j < len(words):
            f.update({f"{off}:lower": words[j].lower(), f"{off}:is_title": words[j].istitle(), f"{off}:pos": pos[j]})
        else:
            f["BOS" if off == -1 else "EOS"] = True
    return f


def sent_features(words, pos):
    return [word_features(words, pos, i) for i in range(len(words))]


def featurise(sents, gold_pos):
    out = []
    for s in sents:
        words = [w for w, *_ in s]
        out.append(sent_features(words, [p for _, p, _ in s] if gold_pos else spacy_pos(words)))
    return out


def train(sents, gold_pos=False):
    crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.1, c2=0.1, max_iterations=100)
    crf.fit(featurise(sents, gold_pos), [[n for *_, n in s] for s in sents])
    return crf


def load_or_train():
    if MODEL_FILE.exists():
        return pickle.loads(MODEL_FILE.read_bytes())
    crf = train(read_conll(DATA / "CONLL2003/train.txt"))
    MODEL_FILE.write_bytes(pickle.dumps(crf))
    return crf


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--gold-pos", action="store_true")
    args = ap.parse_args()
    if args.dev:
        crf = train(read_conll(DATA / "CONLL2003/train.txt"), args.gold_pos) if args.gold_pos else load_or_train()
        dev = read_conll(DATA / "CONLL2003/valid.txt")
        pred = crf.predict(featurise(dev, args.gold_pos))
        print(classification_report([[n for *_, n in s] for s in dev], pred, digits=3))
        top = sorted(crf.state_features_.items(), key=lambda kv: -kv[1])[:20]
        print("strongest features:", ", ".join(f"{a}->{b}" for (a, b), _ in top))
    else:
        crf = load_or_train()
        write_ner_results("crf", lambda toks: fix_iob(crf.predict_single(sent_features(list(toks), spacy_pos(toks)))))
