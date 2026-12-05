"""Fake job/internship module: loads the bundle written by train_job.py."""
import warnings
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import sklearn

from ml.job_text import clean_text

BUNDLE = Path(__file__).parent / "job_model" / "job_bundle.joblib"
MIN_WORDS = 20  # our own cut-off: shorter text gives an unreliable score

RECOMMENDATION = {
    "High": "Do NOT apply yet and never pay any fee (registration, training, "
            "security deposit, laptop). Do not share Aadhaar, PAN or bank details. "
            "Verify the offer on the company's official website or careers page.",
    "Medium": "Borderline: the model can't tell. Check the company on its official "
              "website and LinkedIn, confirm the recruiter's email domain matches the "
              "company, and don't pay anything before a formal interview.",
    "Low": "Few fraud signals found, but this is not a guarantee. Still verify "
           "the recruiter, and never pay money to get a job.",
}
LABEL = {"High": "Likely fraudulent", "Medium": "Borderline: verify before trusting",
         "Low": "Likely genuine"}


@lru_cache(maxsize=1)
def _load():
    if not BUNDLE.exists():
        raise FileNotFoundError("Job model not found. Run `python train_job.py` first.")
    b = joblib.load(BUNDLE)
    if b["sklearn_version"] != sklearn.__version__:
        warnings.warn(f"Model trained with scikit-learn {b['sklearn_version']}, "
                      f"running {sklearn.__version__}. Re-run train_job.py.")
    return b


def predict(text):
    cleaned = clean_text(text)
    if len(cleaned.split()) < MIN_WORDS:
        raise ValueError(f"Please paste more text (at least {MIN_WORDS} words of the posting).")
    b = _load()
    X = b["vectorizer"].transform([cleaned])
    p = float(b["model"].predict_proba(X)[0, 1])
    lo, hi = b["bands"]
    level = "Low" if p < lo else "Medium" if p < hi else "High"

    up, down = [], []
    if b["coef"] is not None and X.nnz:
        row = X.multiply(b["coef"]).tocsr()
        names = b["vectorizer"].get_feature_names_out()
        order = np.argsort(row.data)
        down = [str(names[row.indices[i]]) for i in order[:4] if row.data[i] < 0]
        up = [str(names[row.indices[i]]) for i in order[::-1][:5] if row.data[i] > 0]
    return {
        "risk": round(p * 100, 1),
        "level": level,
        "label": LABEL[level],
        "reasons": up,
        "reasons_down": down,
        "recommendation": RECOMMENDATION[level],
        "score_note": "Estimated from the EMSCAD dataset (English postings, about 5% fraud). "
                      "Treat it as a screening signal, not proof.",
    }
