# Data

Data files are not committed. List every dataset here with its source, so the poster's data section can cite it.

| Dataset | Used for | Source / link | Notes |
| --- | --- | --- | --- |
| Project test set | evaluation (all 3 tasks) | Canvas, released in week 6 | do not commit |
| CoNLL-2003 | NERC training (train.txt) and tuning (valid.txt) | course repo `lab_sessions/lab4/CONLL2003.zip`; unzip with `unzip <path>/CONLL2003.zip -d data -x "__MACOSX/*"` | Tjong Kim Sang & De Meulder (2003) |
| TweetEval sentiment | sentiment training (45,615) / dev (2,000) | `cardiffnlp/tweet_eval` on Hugging Face, `data/download_data.py` | Barbieri et al. (2020), SemEval-2017 Task 4 tweets |
| Airline tweets | sentiment training, domain comparison (4,755) | course repo `lab_sessions/lab3/airlinetweets.zip`, `data/airline_to_csv.py` | Kaggle *Twitter US Airline Sentiment* (Feb 2015) |
| AG News | topic: stand-in until the test labels are known | `fancyzhx/ag_news`, `data/download_data.py` | Zhang et al. (2015) |
| topic_train.csv | topic training for the test labels | `data/build_topic_train.py` | to build after 1 Dec |
