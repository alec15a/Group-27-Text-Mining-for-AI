"""Sentiment system 1 (rule-based): VADER lexicon (Hutto & Gilbert 2014), Lab 3.2.

The compound score in [-1, 1] becomes a label with the authors' neutral band:
compound >= 0.05 positive, <= -0.05 negative, otherwise neutral.

    python src/sentiment_vader.py --dev tweeteval   # score on a training corpus' dev split
    python src/sentiment_vader.py                   # predict the test set -> results/sentiment_vader.csv
"""
import argparse

from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.metrics import classification_report

from common import load_train, write_results

vader = SentimentIntensityAnalyzer()


def predict(texts, band=0.05):
    out = []
    for t in texts:
        c = vader.polarity_scores(t)["compound"]
        out.append("positive" if c >= band else "negative" if c <= -band else "neutral")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", help="evaluate on the dev split of this training corpus instead of the test set")
    args = ap.parse_args()
    if args.dev:
        _, dev = load_train(args.dev)
        print(classification_report(dev["label"], predict(dev["text"]), digits=3))
    else:
        from load_test import load_utterance_test
        test = load_utterance_test()
        scores = [vader.polarity_scores(t)["compound"] for t in test["text"]]
        write_results("sentiment", "vader", test["id"], predict(test["text"]), test["sentiment"],
                      {"text": test["text"], "compound": scores})
