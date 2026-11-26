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

## Output format

Every system writes `results/<task>_<system>.csv` with the columns `id,prediction,gold`.
Then `python src/evaluate.py` prints precision, recall and F1 for every results file.

## Division of work

*(Required on the poster, which is not graded without it. Fill in for each student their part in coding, analysis and the poster.)*

| Student | Coding | Analysis | Poster |
| --- | --- | --- | --- |
| | | | |
| | | | |
| | | | |
| | | | |
