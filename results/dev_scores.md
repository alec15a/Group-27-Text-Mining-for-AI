# Development scores (before the test set)

Scores on held-out parts of the **training** corpora, run on 29 Nov 2026 to check and tune each system.
They are not test results: the poster must report the scores on the course test set (`results/scores.csv` after `bash run_all.sh`).

## NERC: CoNLL-2003 `valid.txt` (3,250 sentences, 5,942 entities), entity-level seqeval

| System | Training data | macro P | macro R | macro F1 | micro F1 |
|---|---|---|---|---|---|
| spaCy `en_core_web_sm` + label map | OntoNotes 5 (not by us) | 0.685 | 0.574 | 0.624 | – |
| CRF (ours), word/shape/POS/±1 context | CoNLL-2003 train | 0.883 | 0.862 | **0.872** | 0.878 |
| BERT `dslim/bert-base-NER` | CoNLL-2003 (not by us) | 0.942 | 0.947 | **0.945** | 0.951 |

BERT and the CRF are trained on the same corpus as this dev set, so these scores are in-domain and optimistic. spaCy is the only out-of-domain system here.
The CRF's strongest features include `next word = 1996-08-27 → B-LOC`: Reuters datelines (*LONDON 1996-08-27*) are a corpus shortcut that will not help on the test set.

## Sentiment: TweetEval validation (2,000 tweets) and airline tweets (10% dev, 476 tweets)

| System | Training data | TweetEval macro F1 | Airline macro F1 |
|---|---|---|---|
| VADER, neutral band ±0.05 | none (lexicon) | 0.556 | 0.602 |
| Naive Bayes, uni+bigram counts, stop words kept | same corpus | 0.600 | 0.820 |
| Linear SVM, uni+bigram TF-IDF, stop words kept | same corpus | **0.646** | **0.835** |
| Twitter-RoBERTa (`cardiffnlp/...-sentiment-latest`) | TweetEval train (not by us) | 0.753 (1,000-tweet sample) | – |

SVM top features: TweetEval *happy, great, love / fuck, stupid, sad, worst*; airline *thanks, great / united, delayed, cancelled* (airline names are a domain shortcut).

## Topic: AG News stand-in (760 test articles; 200 for zero-shot)

The test set's topic labels are not known yet, so AG News (World / Sports / Business / Sci-Tech) is used to check the code.

| System | Training data | macro F1 |
|---|---|---|
| Naive Bayes, counts | AG News train | 0.898 |
| Linear SVM, uni+bigram TF-IDF | AG News train | **0.930** |
| Zero-shot BART-MNLI ("This text is about {label}.") | none | 0.721 |

Shortcut features in the SVM: *reuters reuters, afp afp, canadian press* (news-agency names, not topics).
Zero-shot confuses Sci/Tech with Business (Sci/Tech recall 0.38): label names alone are vague.
