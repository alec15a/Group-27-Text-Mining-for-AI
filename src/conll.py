"""Read CoNLL-2003 files (word POS chunk NER per line, blank line between sentences)."""
def read_conll(path):
    sents, sent = [], []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("-DOCSTART-"):
            if sent:
                sents.append(sent)
                sent = []
            continue
        word, pos, _chunk, ner = line.split()
        sent.append((word, pos, ner))
    if sent:
        sents.append(sent)
    return sents
