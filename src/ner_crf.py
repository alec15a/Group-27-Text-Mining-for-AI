"""System 2 (supervised): CRF trained on CoNLL-2003 with word, shape and context features."""
import sklearn_crfsuite
from seqeval.metrics import classification_report
from conll import read_conll

def word_features(sent, i):
    word, pos = sent[i][0], sent[i][1]
    f = {"bias": 1.0, "lower": word.lower(), "suffix3": word[-3:], "prefix3": word[:3],
         "is_title": word.istitle(), "is_upper": word.isupper(), "has_digit": any(c.isdigit() for c in word),
         "pos": pos}
    for offset in (-1, 1):
        j = i + offset
        if 0 <= j < len(sent):
            w, p = sent[j][0], sent[j][1]
            f.update({f"{offset}:lower": w.lower(), f"{offset}:is_title": w.istitle(), f"{offset}:pos": p})
        else:
            f["BOS" if offset == -1 else "EOS"] = True
    return f

def sent_features(sent):
    return [word_features(sent, i) for i in range(len(sent))]

def train(sents):
    crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.1, c2=0.1, max_iterations=100)
    crf.fit([sent_features(s) for s in sents], [[n for _, _, n in s] for s in sents])
    return crf

if __name__ == "__main__":
    crf = train(read_conll("data/CONLL2003/train.txt"))
    dev = read_conll("data/CONLL2003/valid.txt")
    pred = crf.predict([sent_features(s) for s in dev])
    print(classification_report([[n for _, _, n in s] for s in dev], pred, digits=3))
