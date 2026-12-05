"""Text preparation shared by train_job.py AND the web app (single source of truth,
so training and serving can never drift apart)."""
import re

TEXT_COLS = ["title", "company_profile", "description", "requirements", "benefits"]


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)      # URLs
    text = re.sub(r"<.*?>", " ", text)                # HTML tags
    text = re.sub(r"&[a-z]+;|&#\d+;", " ", text)      # HTML entities (&nbsp; &amp;) - NEW vs original
    text = re.sub(r"[^a-z\s]", " ", text)             # letters only
    return re.sub(r"\s+", " ", text).strip()


def build_text(parts):
    return " ".join("" if p is None or p != p else str(p) for p in parts)
