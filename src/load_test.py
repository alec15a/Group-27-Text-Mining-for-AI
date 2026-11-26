"""Load the project test set into one table (one row per utterance).

The test set is released on Canvas in week 6. Once it is available, fill in
`load_test()` so it returns a pandas DataFrame with at least these columns:

    id         utterance id
    text       the utterance
    sentiment  gold sentiment label
    topic      gold topic label
    tokens     list of tokens
    ner_tags   list of gold IOB tags (same length as tokens)
"""
import pandas as pd

TEST_PATH = "data/test_set"  # adjust to the released file name


def load_test(path=TEST_PATH) -> pd.DataFrame:
    raise NotImplementedError("Fill this in when the test set is released (week 6).")


def print_statistics(df: pd.DataFrame) -> None:
    """Statistics for the poster's data section."""
    print("utterances:", len(df))
    print("tokens:", df["tokens"].str.len().sum())
    for col in ["sentiment", "topic"]:
        print(f"\n{col} distribution:\n", df[col].value_counts())
    tags = df["ner_tags"].explode()
    print("\nNER tag distribution:\n", tags.value_counts())


if __name__ == "__main__":
    print_statistics(load_test())
