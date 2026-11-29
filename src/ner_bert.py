"""NER system 3 (pretrained transformer): BERT-base fine-tuned on CoNLL-2003 (dslim/bert-base-NER,
Lab 4a.4). It already uses the PER/ORG/LOC/MISC labels. Words are passed pre-split so that the
predictions line up with the gold tokens; each word gets the label of its first word piece.

    conda run -n tm-transformers python src/ner_bert.py --dev    # CoNLL-2003 valid.txt
    conda run -n tm-transformers python src/ner_bert.py          # -> results/ner_bert.csv
"""
import argparse

import torch
from seqeval.metrics import classification_report
from transformers import AutoModelForTokenClassification, AutoTokenizer

from common import DATA
from conll import read_conll
from ner_spacy import fix_iob, write_ner_results

MODEL = "dslim/bert-base-NER"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForTokenClassification.from_pretrained(MODEL, use_safetensors=True).eval()


@torch.no_grad()
def predict(tokens):
    enc = tok(tokens, is_split_into_words=True, truncation=True, max_length=512, return_tensors="pt")
    ids = model(**enc).logits[0].argmax(-1).tolist()
    tags, seen = ["O"] * len(tokens), set()
    for pos, w in enumerate(enc.word_ids()):
        if w is not None and w not in seen:
            seen.add(w)
            tags[w] = model.config.id2label[ids[pos]]
    return fix_iob(tags)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    if ap.parse_args().dev:
        sents = read_conll(DATA / "CONLL2003/valid.txt")
        print(classification_report([[n for *_, n in s] for s in sents],
                                    [predict([w for w, *_ in s]) for s in sents], digits=3))
    else:
        write_ner_results("bert", predict)
