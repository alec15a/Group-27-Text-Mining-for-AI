"""System 1: pretrained spaCy NER, mapped to CoNLL labels (PER/ORG/LOC/MISC)."""
import spacy
from spacy.tokens import Doc
from seqeval.metrics import classification_report
from conll import read_conll

MAP = {"PERSON": "PER", "ORG": "ORG", "GPE": "LOC", "LOC": "LOC", "FAC": "LOC",
       "NORP": "MISC", "PRODUCT": "MISC", "EVENT": "MISC", "WORK_OF_ART": "MISC", "LANGUAGE": "MISC"}

nlp = spacy.load("en_core_web_sm")

def predict(tokens):
    doc = nlp(Doc(nlp.vocab, words=tokens))      # keep the gold tokenisation
    tags = []
    for t in doc:
        label = MAP.get(t.ent_type_)
        tags.append("O" if label is None else f"{t.ent_iob_}-{label}")
    # an entity type that was dropped can leave an I- without a B-: fix it
    for i, tag in enumerate(tags):
        if tag.startswith("I-") and (i == 0 or tags[i - 1][2:] != tag[2:]):
            tags[i] = "B-" + tag[2:]
    return tags

if __name__ == "__main__":
    sents = read_conll("data/CONLL2003/valid.txt")
    gold = [[n for _, _, n in s] for s in sents]
    pred = [predict([w for w, _, _ in s]) for s in sents]
    print(classification_report(gold, pred, digits=3))
