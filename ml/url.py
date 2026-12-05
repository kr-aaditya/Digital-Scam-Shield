"""URL / QR / UPI module.

* QR image -> decoded text (pyzbar if available, else OpenCV).
* Web link: URL text model (host-disjoint test F1 ~0.92) + rule-based checks.
  For BARE domains (no path) the model is NOT used: on unseen bare hosts it had a 21%
  false-positive rate, so no percentage is shown and the rules decide.
* UPI payment QR (upi://pay?...): not a web link, the model never saw this format ->
  rule-based checks only ("model not applicable").
Rules are our own heuristics, not validated on data. Overall level = max(model, rules).
"""
import io
import re
import warnings
from functools import lru_cache
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import joblib
import numpy as np
import sklearn

from ml.url_lists import BRANDS, OTHER_TRUSTED, SHORTENERS, SUSPICIOUS_TLDS, UPI_HANDLES
from ml.url_text import normalize_url, registered_domain

BUNDLE = Path(__file__).parent / "url_model" / "url_bundle.joblib"
ORDER = {"Low": 0, "Medium": 1, "High": 2}
ALL_TRUSTED = set().union(*BRANDS.values()) | OTHER_TRUSTED
KW = re.compile(r"(login|log-in|signin|verify|verification|kyc|update|secure|account|wallet|reward|claim|"
                r"refund|unlock|suspend|bonus|gift|cashback|password|webscr|confirm)", re.I)
SCAM_WORDS = re.compile(r"(refund|cashback|reward|prize|lottery|claim|receive|kyc|offer|winner|gift)", re.I)

SCAN_NOTE = (" Remember: scanning a QR code or entering your UPI PIN only ever SENDS money. "
             "You never need either to receive money.")
REC_URL = {
    "High": "Do NOT open this link or enter any details, OTP or PIN on it. Delete the message, or if it "
            "was a QR in a public place it may be a sticker pasted over the real one. Open the "
            "company's official website or app by typing the address yourself. If money was lost, "
            "call 1930 at once and file at cybercrime.gov.in.",
    "Medium": "Suspicious. Don't log in or pay through it. Open the official website or app yourself "
              "instead of this link and check the exact spelling of the domain.",
    "Low": "No strong signs found, but this is not a guarantee. Check the spelling of the address before "
           "logging in, and never type an OTP or PIN on a page you reached through a link.",
}
REC_UPI = {
    "High": "Do NOT pay. This payment QR shows scam signs. Cancel in your UPI app. If you already paid, "
            "call 1930 immediately and file at cybercrime.gov.in." + SCAN_NOTE,
    "Medium": "Be careful. Before entering your PIN, check that the payee name shown in your UPI app is "
              "exactly the shop or person you mean to pay." + SCAN_NOTE,
    "Low": "No scam signs in the QR text itself, but this tool cannot verify who owns the account. Check "
           "that the payee name in your UPI app matches the shop or person before entering your PIN." + SCAN_NOTE,
}


@lru_cache(maxsize=1)
def _load():
    if not BUNDLE.exists():
        raise FileNotFoundError("URL model not found. Run `python train_url.py` first.")
    b = joblib.load(BUNDLE)
    if b["sklearn_version"] != sklearn.__version__:
        warnings.warn(f"Model trained with scikit-learn {b['sklearn_version']}, running "
                      f"{sklearn.__version__}. Re-run train_url.py.")
    return b


def decode_qr(data):
    """QR image bytes -> payload text."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = 25_000_000
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:
        raise ValueError("Could not read that image. Please upload a PNG or JPG of the QR code.")
    out = None
    try:
        from pyzbar.pyzbar import decode as zdecode
        res = zdecode(img.convert("RGB"))
        if res:
            out = res[0].data.decode("utf-8", errors="replace")
    except Exception:
        pass
    if not out:
        try:
            import cv2
            gray = np.array(img.convert("L"))
            gray = cv2.copyMakeBorder(gray, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
            big = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            det = cv2.QRCodeDetector()
            for variant in (gray, big, otsu):
                val, _, _ = det.detectAndDecode(variant)
                if val:
                    out = val
                    break
        except ImportError:
            raise ValueError("QR decoding library missing. Run: pip install opencv-python-headless")
        except Exception:
            pass
    if not out:
        raise ValueError("No QR code found in the image. Try a sharper, closer screenshot.")
    return out[:2000]


def _level(p, bands):
    return "Low" if p < bands[0] else "Medium" if p < bands[1] else "High"


def analyze(text, from_qr=False):
    payload = text.strip()
    if not payload:
        raise ValueError("Upload a QR image or paste a link / UPI payment link.")
    low = payload.lower()
    if low.startswith("upi:"):
        return _analyze_upi(payload, from_qr)
    m = re.match(r"^([a-z][a-z0-9+.-]*):(?!\d+(/|$))", low)
    if m and "." not in m.group(1) and m.group(1) not in ("http", "https"):
        raise ValueError(f"This is '{m.group(1)}:' content, not a web link or UPI payment. "
                         "Only web links and UPI payment QR codes are supported here.")
    return _analyze_url(payload, from_qr)


def _analyze_url(payload, from_qr):
    url = payload if re.match(r"^https?://", payload, re.I) else "http://" + payload
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
    except ValueError:
        raise ValueError("That doesn't look like a valid web address.")
    if not host or " " in host:
        raise ValueError("Couldn't find a website address in that text.")
    rd = registered_domain(host)
    tld = host.rsplit(".", 1)[-1]
    rest = (parts.path + "?" + parts.query).lower()
    bare = parts.path in ("", "/") and not parts.query and not parts.fragment
    crit, minor = [], []

    if "@" in parts.netloc:
        crit.append("Contains '@': the browser goes to the part AFTER the @, not the name before it")
    if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host):
        crit.append("Uses a raw IP address instead of a website name")
    if rd in SHORTENERS:
        minor.append("Shortened link: it hides the real destination")
    if "xn--" in host:
        minor.append("Uses punycode (look-alike characters can imitate a real name)")
    if payload.lower().startswith("http://"):          # only if the user/QR actually said http://
        minor.append("Uses plain HTTP, not HTTPS")
    susp_tld = tld in SUSPICIOUS_TLDS
    if susp_tld:
        minor.append(f"Uses the '.{tld}' ending, which is common in scam sites")
    if len(host.split(".")) >= 5:
        minor.append("Very many sub-domain parts")
    if host.count("-") >= 3:
        minor.append("Many hyphens in the domain name")
    if len(payload) >= 100:
        minor.append("Unusually long link")
    kws = sorted(set(k.lower() for k in KW.findall(host + rest)))
    if kws:
        minor.append("Contains words like: " + ", ".join(kws[:4]))

    imp = []
    for brand, legit in BRANDS.items():
        in_host = (brand in host) if len(brand) >= 4 else (brand in re.split(r"[^a-z0-9]+", host))
        in_path = len(brand) >= 4 and brand in rest
        if (in_host or in_path) and rd not in legit:
            imp.append((brand, in_host))
    if imp:
        b, in_host = imp[0]
        msg = f"Mentions '{b}' but the domain is {rd}, not a known {b} domain"
        if (in_host and (susp_tld or "-" in host or kws)) or (not in_host and kws):
            crit.append(msg + " (typical impersonation)")
        else:
            minor.append(msg)
    trusted = rd in ALL_TRUSTED and not imp and not crit

    rule_level = "High" if crit else "Medium" if len(minor) >= 2 else "Low"
    flags = crit + minor
    note_trust = None
    if bare:
        level, p = rule_level, None
        label = {"High": "Likely phishing (rule-based)", "Medium": "Suspicious (rule-based)",
                 "Low": "No red flags found (address pattern only)"}[level]
        note = ("No percentage shown: the text model is unreliable on bare domains (21% false alarms on "
                "unseen hosts), so only the rule checks above were used. Website reputation and age were NOT checked.")
    else:
        b = _load()
        n = normalize_url(payload)
        p = float(b["model"].predict_proba(b["feats"].transform([n]))[0, 1])
        ml_level = _level(p, b["bands"])
        level = max(ml_level, rule_level, key=ORDER.get)
        if trusted and rule_level == "Low" and ORDER[level] > 1:
            level, note_trust = "Medium", "known domain: the model's alarm may be dataset noise, check the exact page"
        if level == ml_level == rule_level:
            label = {"High": "Likely phishing", "Medium": "Suspicious", "Low": "Likely safe"}[level]
        elif ORDER[rule_level] > ORDER[ml_level]:
            label = f"Raised to {level} by red flags (the URL model alone said {ml_level})"
        elif note_trust:
            label = f"Medium: {note_trust}"
        else:
            label = f"{level}: decided by the URL model (no strong red flags found)"
        note = ("Percentage = URL model estimate (trained on PhishTank-era data; assumes bad and good are "
                "equally common, so real-world risk is lower). Red flags are our own rules, not model output.")
    rec = REC_URL[level] + (" If you scanned this QR in a shop or public place, check it is not a sticker "
                            "pasted over the real one." if from_qr and level != "Low" else "")
    return {"risk": -1.0 if p is None else round(p * 100, 1), "level": level, "label": label, "flags": flags,
            "reasons": [], "reasons_down": [], "recommendation": rec, "score_note": note,
            "payload": payload[:300], "kind": "URL", "store_text": payload}


def _analyze_upi(payload, from_qr):
    q = parse_qs(payload.split("?", 1)[1]) if "?" in payload else {}
    g = lambda k: unquote((q.get(k) or [""])[0]).strip()
    pa, pn, am, tn = g("pa"), g("pn"), g("am"), g("tn")
    crit, minor = [], []
    if not re.fullmatch(r"[\w.\-]{2,}@[a-zA-Z0-9]{2,}", pa):
        crit.append("The payee address (pa) is missing or malformed")
    else:
        handle = pa.split("@")[1].lower()
        if handle not in UPI_HANDLES:
            minor.append(f"Unrecognised UPI handle '@{handle}' (our list is incomplete, so check the payee name)")
    if SCAM_WORDS.search(pn + " " + tn):
        crit.append("Payee name or note uses refund/reward/cashback-style wording (common in 'pay to receive' scams)")
    if not pn:
        minor.append("No payee name in the QR")
    try:
        amt = float(am) if am else None
    except ValueError:
        amt = None
        crit.append("The amount field is not a valid number")
    if amt is not None:
        minor.append(f"The QR pre-fills an amount of Rs {amt:g}. Check it matches what you owe")
        if amt >= 10000:
            minor.append("Large amount (Rs 10,000 or more)")
    level = "High" if crit else "Medium" if len(minor) >= 2 else "Low"
    masked = re.sub(r"\d{4,}", "XXXX", payload)
    return {"risk": -1.0, "level": level, "label": "UPI payment QR: ML model not applicable, rule checks only",
            "flags": crit + minor, "reasons": [], "reasons_down": [], "recommendation": REC_UPI[level],
            "score_note": "This is a UPI payment instruction, not a web link. The URL model never saw this "
                          "format, so no percentage is shown. The rules are our own heuristics.",
            "payload": masked[:300], "kind": "UPI", "store_text": masked}
