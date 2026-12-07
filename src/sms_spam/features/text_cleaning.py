import html
import re


def replace_patterns(text: str) -> str:
    """Replace URLs, emails, money amounts, phone numbers and other numbers with tokens."""
    text = re.sub(r"http\S+|www\.\S+", " urltoken ", text)
    text = re.sub(r"\S+@\S+", " emailtoken ", text)
    text = re.sub(r"[£$€]\s?\d+", " moneytoken ", text)
    text = re.sub(r"\d{5,}", " phonetoken ", text)
    text = re.sub(r"\d+", " numtoken ", text)
    return text


def clean_text(text: str) -> str:
    """Full SMS cleaning: decode HTML, map placeholders, replace patterns, keep only letters."""
    text = html.unescape(text)
    text = text.lower()
    text = re.sub(r"<(#|decimal|time)>", " numtoken ", text)
    text = re.sub(r"<url>", " urltoken ", text)
    text = re.sub(r"<email>", " emailtoken ", text)
    text = replace_patterns(text)
    text = text.replace("'", "")
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text