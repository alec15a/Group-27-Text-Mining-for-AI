#!/bin/bash
# Run every system on the test set (data/test/, or TEST_DIR=...), then score and analyse.
#   bash run_all.sh                       # real test set in data/test/
#   TEST_DIR=tests/mock bash run_all.sh   # mock test set: checks that everything runs
set -e
cd "$(dirname "$0")/src"
PY=${PY:-python}                                   # Anaconda base
TF=${TF:-conda run -n tm-transformers python}      # transformers environment
TOPIC_TRAIN=${TOPIC_TRAIN:-../data/topic_train.csv}

$PY load_test.py
$PY ner_spacy.py
$PY ner_crf.py
$TF ner_bert.py
$PY sentiment_vader.py
$PY sentiment_classifier.py --model nb  --train tweeteval
$PY sentiment_classifier.py --model svm --train tweeteval
$PY sentiment_classifier.py --model svm --train airline
$TF sentiment_roberta.py
if [ -f "$TOPIC_TRAIN" ] || [ "$TOPIC_TRAIN" = agnews ]; then
  $PY topic_classifier.py --model nb  --train "$TOPIC_TRAIN"
  $PY topic_classifier.py --model svm --train "$TOPIC_TRAIN"
else
  echo "!! $TOPIC_TRAIN not found: build it with data/build_topic_train.py; skipping supervised topic systems"
fi
$TF topic_zeroshot.py
$PY evaluate.py
$PY error_analysis.py
