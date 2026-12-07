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
        FunctionTransformer(clean_series, feature_names_out=text_feature_name),
        TfidfVectorizer(ngram_range=(1, 2), min_df=2),
    )
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3)
    hand = make_pipeline(
        FunctionTransformer(hand_features, feature_names_out=hand_feature_names),
        MinMaxScaler(),
    )
    return FeatureUnion([("word", word), ("char", char), ("hand", hand)])

HAND_FEATURES = ["n_chars", "n_digits", "upper_ratio", "n_exclaim", "n_ellipsis", "has_url", "has_currency"]


def text_feature_name(transformer, input_features):
    """Name of the single text column produced by clean_series."""
    return ["message"]


def hand_feature_names(transformer, input_features):
    """Column names produced by hand_features."""
    return HAND_FEATURES