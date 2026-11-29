"""Sentiment system 2 (supervised): bag-of-words Naive Bayes or TF-IDF linear SVM, Lab 3.3.

Lab 3 Q8: keeping stop words (not, no, don't) and adding bigrams helps, so both are used.
The vectorizer is fitted on the training data only.

    python src/sentiment_classifier.py --model svm --train tweeteval --dev
    python src/sentiment_classifier.py --model svm --train tweeteval     # -> results/sentiment_svm-tweeteval.csv
"""
import argparse

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from common import load_train, write_results


def build(model: str):
    if model == "nb":
        return make_pipeline(CountVectorizer(ngram_range=(1, 2), min_df=2, lowercase=True), MultinomialNB(alpha=0.5))
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), LinearSVC(C=0.5))


def top_features(pipe, n=15):
    """'Right reasons' check: the n strongest features per class."""
    vec, clf = pipe.steps[0][1], pipe.steps[-1][1]
    names = vec.get_feature_names_out()
    weights = clf.feature_log_prob_ if hasattr(clf, "feature_log_prob_") else clf.coef_
    for label, w in zip(clf.classes_, weights):
        if hasattr(clf, "feature_log_prob_"):          # NB: how much more likely than in the other classes
            w = w - weights.mean(axis=0)
        print(f"{label:>9}:", ", ".join(names[i] for i in w.argsort()[::-1][:n]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["nb", "svm"], default="svm")
    ap.add_argument("--train", default="tweeteval", help="tweeteval | airline | path to CSV with text,label")
    ap.add_argument("--dev", action="store_true", help="evaluate on the dev split instead of the test set")
    args = ap.parse_args()
    train, dev = load_train(args.train)
    pipe = build(args.model).fit(train["text"], train["label"])
    if args.dev:
        print(classification_report(dev["label"], pipe.predict(dev["text"]), digits=3))
        top_features(pipe)
    else:
        from load_test import load_utterance_test
        test = load_utterance_test()
        name = f"{args.model}-{args.train}" if args.train in {"tweeteval", "airline"} else args.model
        write_results("sentiment", name, test["id"], pipe.predict(test["text"]), test["sentiment"],
                      {"text": test["text"]})
