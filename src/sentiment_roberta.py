"""Sentiment system 3 (pretrained transformer, no training by us): Twitter-RoBERTa fine-tuned on
TweetEval sentiment (cardiffnlp/twitter-roberta-base-sentiment-latest; Loureiro et al. 2022).
Run in the transformers environment:

    conda run -n tm-transformers python src/sentiment_roberta.py --dev tweeteval
    conda run -n tm-transformers python src/sentiment_roberta.py    # -> results/sentiment_roberta.csv
"""
import argparse

from sklearn.metrics import classification_report
from transformers import pipeline

from common import load_train, write_results

MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
# safetensors weights from Hugging Face's official conversion bot (SFconvertbot); torch < 2.6 cannot load the .bin
REVISION = "refs/pr/43"


def predict(texts):
    clf = pipeline("sentiment-analysis", model=MODEL, revision=REVISION, truncation=True, max_length=128)
    return [r["label"].lower() for r in clf(list(texts), batch_size=32)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev")
    args = ap.parse_args()
    if args.dev:
        _, dev = load_train(args.dev)
        dev = dev.sample(min(len(dev), 1000), random_state=0)
        print(classification_report(dev["label"], predict(dev["text"]), digits=3))
    else:
        from load_test import load_utterance_test
        test = load_utterance_test()
        write_results("sentiment", "roberta", test["id"], predict(test["text"]), test["sentiment"],
                      {"text": test["text"]})
