# Poster draft: Group 27, Text Mining for AI

Text for the one-page poster, ordered by the rubric. Everything marked **[TEST]** is filled in after
`bash run_all.sh` on the test set (from `results/scores.csv`, `results/errors_*.csv`, `python src/load_test.py`).
**[GROUP]** = the group must write this itself.

---

## Header
**Entities, sentiment and topics in [TEST: kind of utterances]: comparing rule-based, supervised and pretrained systems**
Group 27: [GROUP: names and student numbers] · Code: https://github.com/alec15a/Group-27-Text-Mining-for-AI

## 1. Tasks and data (Data usage, 15 pts)

**Tasks.** (1) NERC: label every token with PER/ORG/LOC/MISC in IOB format. (2) Sentiment: positive/negative/neutral per utterance. (3) Topic: [TEST: labels] per utterance.

**Test set** (course, week 6): [TEST: n utterances, n tokens, mean length; sentiment distribution; topic distribution; entities per type]. Evaluated only on this set.

**Training data**

| Corpus | Task | Source / collection | Size | Labels |
|---|---|---|---|---|
| CoNLL-2003 (Tjong Kim Sang & De Meulder 2003) | NERC (CRF) | Reuters news 1996, hand-annotated | 14,041 sentences, 203,621 tokens (dev 3,250) | PER 6,600, ORG 6,321, LOC 7,140, MISC 3,438 |
| TweetEval sentiment (Barbieri et al. 2020; SemEval-2017 Task 4) | sentiment (NB, SVM) | English tweets, crowd-annotated | 45,615 train / 2,000 dev; 19.2 words on average | neutral 45%, positive 39%, negative 16% |
| Airline tweets (Lab 3; Kaggle *Twitter US Airline Sentiment*) | sentiment (SVM, domain comparison) | tweets to 6 US airlines, Feb 2015 | 4,755; 14.0 words | neg 1,750, neu 1,515, pos 1,490 |
| [TEST: topic training corpus, built with `data/build_topic_train.py`] | topic (NB, SVM) | [source] | [n per label] | [labels] |

Pretrained models (not trained by us): spaCy `en_core_web_sm` (OntoNotes 5), `dslim/bert-base-NER` (CoNLL-2003), `cardiffnlp/twitter-roberta-base-sentiment-latest` (TweetEval; Loureiro et al. 2022), `facebook/bart-large-mnli` (MultiNLI; zero-shot).

**Label mapping.** spaCy: PERSON→PER, ORG→ORG, GPE/LOC/FAC→LOC, NORP/PRODUCT/EVENT/WORK_OF_ART/LANGUAGE→MISC, rest→O; orphan I- tags become B-. Sentiment labels already match. Topic: [TEST: mapping].

## 2. Approaches (Methodology and NLP, 15 pts)

Input is the **test set's own tokens** (no re-tokenisation; spaCy gets `Doc(words=tokens)`, BERT gets pre-split words and the first word piece decides).

| Task | System | Type | Features / parameters | Why (lectures, literature) |
|---|---|---|---|---|
| NERC | spaCy sm | off-the-shelf | CNN, OntoNotes labels mapped | baseline; L1 toolkits |
| NERC | **CRF** | **supervised (ours)** | lower-cased word, prefix/suffix 3, word shape, is_title/is_upper/has_digit, POS (spaCy), same for ±1 word; L-BFGS, c1 = c2 = 0.1, 100 iterations | Lab 4 SVM lacked context (macro F1 0.65); a CRF models tag transitions (I-ORG never after O). L5, J&M ch. 17 |
| NERC | BERT-base NER | pretrained transformer | fine-tuned on CoNLL-2003 | contextual embeddings handle unseen names; Yadav & Bethard 2018 |
| Sentiment | VADER | rule-based lexicon | compound score, neutral band ±0.05 | domain-independent; handles negation, intensifiers, emoji; Hutto & Gilbert 2014, J&M ch. 22 |
| Sentiment | **NB / SVM** | **supervised (ours)** | uni+bigrams, **stop words kept** (*not, no*), min_df 2; NB counts α 0.5; SVM sublinear TF-IDF, C 0.5 | Lab 3 Q8: bigrams and negation words +0.02 macro F1; L4 |
| Sentiment | Twitter-RoBERTa | pretrained transformer | fine-tuned on TweetEval | transfer learning; Sun et al. 2019 |
| Topic | **NB / SVM** | **supervised (ours)** | TF-IDF uni+bigrams, English stop words removed, sublinear tf | strong linear baseline for text categorisation; Saigal & Khanna 2020, L6 |
| Topic | zero-shot BART-MNLI | no training data | hypothesis "This text is about {label}." | works with only the label names; compares with supervised |

Training data domain matters more than the classifier (Lab 3: 0.82 in-domain vs 0.48 cross-domain), so the SVM is trained on two corpora (TweetEval vs airline) to measure domain shift. Every system writes `results/<task>_<system>.csv`; one script scores all of them.

## 3. Results and error analysis (Analysis and discussion, 15 pts)

Headline metric: **macro F1** (classes are unbalanced; L3). The majority baseline is shown for reference.

[TEST: three compact tables from `results/scores.csv`: NERC (entity-level P/R/F1 per system), sentiment (incl. majority), topic (incl. majority)]

[TEST: one confusion matrix, the most telling one, from `results/confusion_*.png`]

**Error analysis** (`results/errors_*.csv`, `python src/error_analysis.py`). Fill in with real test examples (gold / prediction / cause). Hypotheses to check, based on the dev runs:
- NERC: **ORG↔LOC metonymy** (*Barcelona*, *Arsenal* = teams; spaCy labels them LOC or misses them); **MISC titles** of books and films (*Harry Potter*, *The Dark Knight*) predicted as PER; **lower-case or informal text** removes the capitalisation cue the CRF depends on; boundary errors on long names.
- Sentiment: **neutral utterances with polar words** (VADER); **negation and sarcasm**; domain words (*boring*, *lost*, *spoiler*); airline-trained SVM fails on other domains (*united* = negative).
- Topic: **very short utterances** (accuracy by length table); **shared vocabulary** between topics; training texts of a different genre (news vs opinions).
- Systems compared on the same items: [TEST: "A right & B wrong" counts from error_analysis.py].
- **Right reasons**: top SVM features per class; CRF dateline shortcut (*1996-08-27 → LOC*); agency names (*reuters*, *afp*) in topic features; airline names in sentiment features.

## 4. Conclusions, limitations, improvements (Clarity, 5 pts)
[TEST: what worked best per task and why]. Limitations: small test set, training data from other genres, pretrained models trained on the dev corpora (optimistic dev scores), transformers not fine-tuned by us (CPU only). Improvements: in-domain training data, fine-tuning on a small in-domain sample, gazetteers for titles/teams, case-robust features.

**Division of work** [GROUP: required, otherwise not graded; every student must have a part in all three]
- Student 1: coding …, analysis …, poster …
- Student 2: coding …, analysis …, poster …
- Student 3: coding …, analysis …, poster …
- Student 4: coding …, analysis …, poster …

**References**: Barbieri et al. 2020 (TweetEval); Hutto & Gilbert 2014 (VADER); Jurafsky & Martin, SLP3 ch. 4, 17, 22; Loureiro et al. 2022 (TimeLMs); Lewis et al. 2020 (BART); Yin et al. 2019 (zero-shot); Saigal & Khanna 2020; Sun et al. 2019; Tjong Kim Sang & De Meulder 2003; Yadav & Bethard 2018; Zhang et al. 2015 (AG News).
