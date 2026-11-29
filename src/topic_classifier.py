"""Topic system 1 (supervised): TF-IDF + linear SVM or bag-of-words Naive Bayes (Lab 6 assignment).

Training data must have the test set's topic labels (or be mapped to them with LABEL_MAP).
Until the test labels are known, AG News (World/Sports/Business/Sci/Tech) is the stand-in.
For the real test set, build data/topic_train.csv (columns text,label) with data/build_topic_train.py.

    python src/topic_classifier.py --model svm --train agnews --dev
    python src/topic_classifier.py --model svm --train data/topic_train.csv    # -> results/topic_svm.csv
"""
import argparse

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from common import load_train, write_results
from sentiment_classifier import top_features

# training label -> test label (fill in once the test labels are known; unmapped labels are kept)
LABEL_MAP = {}


def build(model):
    if model == "nb":
        return make_pipeline(CountVectorizer(stop_words="english", min_df=2), MultinomialNB(alpha=0.1))
    return make_pipeline(TfidfVectorizer(sublinear_tf=True, min_df=2, stop_words="english", ngram_range=(1, 2)),
                         LinearSVC(C=0.5))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["nb", "svm"], default="svm")
    ap.add_argument("--train", default="agnews")
    ap.add_argument("--dev", action="store_true")
    args = ap.parse_args()
    train, dev = load_train(args.train)
    train = train.assign(label=train["label"].map(lambda l: LABEL_MAP.get(l, l)).str.lower())
    dev = dev.assign(label=dev["label"].map(lambda l: LABEL_MAP.get(l, l)).str.lower())
    pipe = build(args.model).fit(train["text"], train["label"])
    if args.dev:
        print(classification_report(dev["label"], pipe.predict(dev["text"]), digits=3))
        top_features(pipe)
    else:
        from load_test import load_utterance_test
        test = load_utterance_test()
        write_results("topic", args.model, test["id"], pipe.predict(test["text"]), test["topic"], {"text": test["text"]})
