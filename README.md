# Group 27 – Text Mining for AI (VU) final project

Poster project: **named-entity recognition (NERC)**, **sentiment analysis** and **topic analysis** on the course's test set.

## Layout

```text
data/        links and download scripts only (no large or course data files are committed)
src/         code: load_test.py, one script per system (ner_*.py, sentiment_*.py, topic_*.py), evaluate.py
results/     predictions per system as CSV (<task>_<system>.csv) + scores
notebooks/   error analysis and figures for the poster
```

## Environments

* **Main** (Anaconda base): NLTK, spaCy (`en_core_web_sm`), scikit-learn, gensim.
* **Transformers** (separate conda env, e.g. `tm-transformers`): PyTorch, `transformers`, `simpletransformers`.

## Systems

| Task | System | Script | Env | Type |
| --- | --- | --- | --- | --- |
| NERC | spaCy `en_core_web_sm` + label map | `src/ner_spacy.py` | base | off-the-shelf |
| NERC | CRF on CoNLL-2003 | `src/ner_crf.py` | base | **supervised (ours)** |
| NERC | BERT `dslim/bert-base-NER` | `src/ner_bert.py` | transformers | pretrained |
| Sentiment | VADER | `src/sentiment_vader.py` | base | rule-based |
| Sentiment | NB / SVM on TweetEval or airline tweets | `src/sentiment_classifier.py` | base | **supervised (ours)** |
| Sentiment | Twitter-RoBERTa | `src/sentiment_roberta.py` | transformers | pretrained |
| Topic | NB / SVM | `src/topic_classifier.py` | base | **supervised (ours)** |
| Topic | zero-shot BART-MNLI | `src/topic_zeroshot.py` | transformers | no training data |

Every script has a `--dev` mode that scores it on held-out training data (results in `results/dev_scores.md`).

## When the test set is released

1. Put the files from Canvas in `data/test/` and run `python src/load_test.py` (statistics for the poster). Adapt `src/load_test.py` if the format differs.
2. Build topic training data for the test set's topic labels: fill `SOURCES` in `data/build_topic_train.py`, run it.
3. Run everything: `bash run_all.sh` (set `PY`/`TF` to the two environments' python if needed). This writes all predictions, `results/scores.csv`, reports, confusion matrices and `results/errors_*.csv`.
4. Fill the **[TEST]** parts of `poster/poster_draft.md`.

Check the pipeline any time with the mock test set: `TEST_DIR=tests/mock TOPIC_TRAIN=agnews bash run_all.sh` (example output in `tests/mock/example_results/`).

## Setup

```bash
python -m spacy download en_core_web_sm
pip install sklearn-crfsuite seqeval                       # base env
conda run -n tm-transformers pip install seqeval           # transformers env
conda run -n tm-transformers python data/download_data.py  # TweetEval + AG News
unzip <ba-text-mining>/lab_sessions/lab4/CONLL2003.zip -d data -x "__MACOSX/*"
python data/airline_to_csv.py <ba-text-mining>/lab_sessions/lab3/airlinetweets/airlinetweets
```

## Output format

Every system writes `results/<task>_<system>.csv` with the columns `id,prediction,gold`.
Then `python src/evaluate.py` scores every file (macro P/R/F1, accuracy, seqeval entity scores for NERC, a majority baseline) and `python src/error_analysis.py` lists the errors.

## Division of work

*(Required on the poster, which is not graded without it. Fill in for each student their part in coding, analysis and the poster.)*

| Student | Coding | Analysis | Poster |
| --- | --- | --- | --- |
| | | | |
| | | | |
| | | | |
| | | | |
