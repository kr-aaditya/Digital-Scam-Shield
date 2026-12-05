"""SMS / phishing text module = ML estimate + rule-based red flags.

The ML part was trained on the 2011 SMS Spam Collection (UK/Singapore spam), so it
cannot recognise modern Indian bank/UPI/KYC phishing. The rules below are OUR OWN
heuristics based on common scam tactics; they have not been validated on data.
The overall level is the higher of the two, and the page says which one decided.
"""
import re
import warnings
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import sklearn

from ml.sms_text import clean_text

BUNDLE = Path(__file__).parent / "sms_model" / "sms_bundle.joblib"
MIN_CHARS = 15
ORDER = {"Low": 0, "Medium": 1, "High": 2}

LINK = re.compile(r"https?://|www\.|\b(?:bit\.ly|tinyurl\.com|t\.co|goo\.gl|cutt\.ly|rb\.gy)/", re.I)
SECRET = re.compile(r"\b(?:share|send|tell|provide|give|enter|reply with|submit)\b[^.]{0,40}?"
                    r"\b(?:otp|pin|cvv|password|passcode|card number)\b", re.I)
NEGATION = re.compile(r"(?:do not|don'?t|never|not)\s*$", re.I)
APK = re.compile(r"\.apk\b|\b(?:install|download)\b[^.]{0,20}\b(?:app|apk)\b", re.I)
THREAT = re.compile(r"\b(?:kyc|account|card|sim|number)\b[^.]{0,50}"
                    r"\b(?:block(?:ed)?|suspend(?:ed)?|deactivat\w*|expire[sd]?|freez\w*|clos(?:ed|ure)|disconnect\w*)\b", re.I)
URGENT = re.compile(r"\b(?:urgent(?:ly)?|immediately|act now|last chance|expires? today|"
                    r"within \d+ ?(?:hours?|hrs?|minutes?|mins?))\b", re.I)
PRIZE = re.compile(r"\b(?:you(?:'ve| have)? won|winner|lottery|congratulations|claim (?:your )?(?:prize|reward|gift)|cashback)\b", re.I)
PAYMENT = re.compile(r"\b(?:collect request|approve (?:the )?request|refund|processing fee|registration fee)\b", re.I)

UTIL = re.compile(r"\b(?:electricity|power|gas|water|bill|connection|meter|supply)\b", re.I)
CUT = re.compile(r"\b(?:disconnect\w*|cut ?off|discontinu\w*|stopped|suspended|barred)\b", re.I)
CALLME = re.compile(r"\b(?:call|contact|whatsapp|dial|reach)\b", re.I)
MOBILE = r"(?<!\d)(?:\+?91[\s-]*)?[6-9]\d{4}[\s-]?\d{5}(?!\d)"
CALL_MOBILE = re.compile(r"\b(?:call|contact|whatsapp|dial|reach|ring)\b[^.]{0,60}?" + MOBILE, re.I)
TXN = re.compile(r"\b(?:debited|credited|withdrawn|spent|purchased?|txn|transaction)\b", re.I)
ACCT = re.compile(r"\b(?:a/c|acct|account|card|upi)\b", re.I)
AMT = re.compile(r"\b(?:inr|rs\.?|\u20b9)\s?[\d,]+", re.I)

REC_TXN_LOW = ("This looks like a normal bank transaction alert, but scammers copy this exact format. If you did "
               "NOT make the payment, do not call any number written in the SMS. Open your bank's app or call the "
               "number printed on your card. If money was stolen, call 1930 and file at cybercrime.gov.in.")

RECOMMENDATION = {
    "High": "Do NOT click any link, call any number in the message, install any app, "
            "or share an OTP, PIN, CVV or password. Banks never ask for these. If you "
            "are worried, contact your bank using the number on your card or its official "
            "app. Report it: Chakshu on sancharsaathi.gov.in. If money was lost, call 1930 "
            "immediately and file at cybercrime.gov.in.",
    "Medium": "Suspicious. Don't click links or reply yet. Check the sender and the claim "
              "through the company's official app or website, not through this message.",
    "Low": "No strong signs found, but this is not a guarantee. Don't share OTPs or PINs "
           "with anyone, and open links only if you were expecting the message.",
}


@lru_cache(maxsize=1)
def _load():
    if not BUNDLE.exists():
        raise FileNotFoundError("SMS model not found. Run `python train_sms.py` first.")
    b = joblib.load(BUNDLE)
    if b["sklearn_version"] != sklearn.__version__:
        warnings.warn(f"Model trained with scikit-learn {b['sklearn_version']}, "
                      f"running {sklearn.__version__}. Re-run train_sms.py.")
    return b


def rule_flags(text):
    """Returns (flags, level). Critical flag -> High; two or more minor -> Medium."""
    critical, minor = [], []
    has_link = bool(LINK.search(text))
    for m in SECRET.finditer(text):
        if not NEGATION.search(text[max(0, m.start() - 15):m.start()]):
            critical.append("Asks you to share or enter an OTP, PIN, CVV or password")
            break
    if APK.search(text):
        critical.append("Asks you to install an app / APK")
    if THREAT.search(text) and has_link:
        critical.append("Threatens to block an account, KYC or SIM and pushes a link")
    elif THREAT.search(text):
        minor.append("Threatens to block or suspend an account, KYC or SIM")
    if has_link:
        minor.append("Contains a link")
    if URGENT.search(text):
        minor.append("Creates urgency")
    if PRIZE.search(text):
        minor.append("Prize, lottery or reward claim")
    if PAYMENT.search(text):
        minor.append("Mentions a refund, fee or payment request")
    utility_cut = bool(UTIL.search(text) and CUT.search(text))
    if utility_cut and (CALLME.search(text) or has_link):
        critical.append("Threatens a service cut-off (electricity, gas, water, bill) and tells you to call or click: "
                        "a widely reported scam")
    elif utility_cut:
        minor.append("Threatens a service cut-off")
    if CALL_MOBILE.search(text):
        msg = "Tells you to call or contact a personal mobile number (banks and utilities use official toll-free lines)"
        (critical if (THREAT.search(text) or utility_cut or URGENT.search(text)) else minor).append(msg)
    level = "High" if critical else "Medium" if len(minor) >= 2 else "Low"
    return critical + minor, level


def _is_txn_alert(text):
    return not LINK.search(text) and bool(TXN.search(text) and ACCT.search(text) and AMT.search(text))


def predict(text):
    if len(text.strip()) < MIN_CHARS:
        raise ValueError(f"Please paste the full message (at least {MIN_CHARS} characters).")
    if _is_txn_alert(text):
        flags, level = rule_flags(text)
        return {"risk": -1.0, "level": level, "flags": flags, "reasons": [], "reasons_down": [],
                "label": ("Looks like a bank transaction alert: ML model not applicable, rule checks only"
                          if level == "Low" else f"Transaction-style alert with red flags: {level}"),
                "recommendation": REC_TXN_LOW if level == "Low" else RECOMMENDATION[level],
                "score_note": "No percentage shown: the text model scored genuine bank alerts as ~90% spam "
                              "(it learned 'call + long number + immediately' from 2011 UK spam), so only the "
                              "rule checks were used. A fake alert can look identical to a real one."}
    b = _load()
    X = b["vectorizer"].transform([clean_text(text)])
    p = float(b["model"].predict_proba(X)[0, 1])
    lo, hi = b["bands"]
    ml_level = "Low" if p < lo else "Medium" if p < hi else "High"
    flags, rule_level = rule_flags(text)
    level = max(ml_level, rule_level, key=ORDER.get)

    if level == ml_level and level == rule_level:
        label = {"High": "Likely phishing/spam", "Medium": "Suspicious", "Low": "Likely safe"}[level]
    elif ORDER[rule_level] > ORDER[ml_level]:
        label = f"Raised to {level} by red flags (the text model alone said {ml_level})"
    else:
        label = f"{level}: decided by the text model (no strong red flags found)"

    up = []
    if b["coef"] is not None and X.nnz:
        row = X.multiply(b["coef"]).tocsr()
        names = b["vectorizer"].get_feature_names_out()
        order = np.argsort(row.data)[::-1][:5]
        up = [str(names[row.indices[i]]) for i in order if row.data[i] > 0]
    return {
        "risk": round(p * 100, 1),
        "level": level,
        "label": label,
        "flags": flags,
        "reasons": up,
        "reasons_down": [],
        "recommendation": RECOMMENDATION[level],
        "score_note": "The percentage is the text model's estimate only (trained on the 2011 "
                      "SMS Spam Collection). Red flags are our own rules, not model output.",
    }
