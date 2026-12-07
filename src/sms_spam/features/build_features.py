import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler

from sms_spam.features.text_cleaning import clean_text


def clean_series(msgs) -> pd.Series:
    """Apply clean_text to every message (accepts a Series or a list of strings)."""
    return pd.Series(msgs).apply(clean_text)


def hand_features(msgs) -> pd.DataFrame:
    """Simple surface statistics per message, computed on the raw text."""
    msgs = pd.Series(msgs)
    return pd.DataFrame({
        "n_chars": msgs.str.len(),
        "n_digits": msgs.str.count(r"\d"),
        "upper_ratio": msgs.str.count(r"[A-Z]") / msgs.str.len().clip(lower=1),
        "n_exclaim": msgs.str.count("!"),
        "n_ellipsis": msgs.str.count(r"\.\.+"),
        "has_url": msgs.str.contains(r"http|www\.", case=False).astype(int),
        "has_currency": msgs.str.contains(r"[£$€]").astype(int),
    })


def build_features() -> FeatureUnion:
    """Word TF-IDF on cleaned text + char n-gram TF-IDF on raw text + scaled hand features."""
    word = make_pipeline(
        FunctionTransformer(clean_series),
        TfidfVectorizer(ngram_range=(1, 2), min_df=2),
    )
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3)
    hand = make_pipeline(
        FunctionTransformer(hand_features),
        MinMaxScaler(),
    )
    return FeatureUnion([("word", word), ("char", char), ("hand", hand)])