"""Cross-module fusion: links hidden inside an SMS or a job posting are run through the
URL/UPI module, and the overall level becomes the HIGHEST of (text level, worst link level).
Same "max of model and rules" idea already used in sms.py and url.py.
The percentage is NOT changed: it stays the text model's own estimate.
"""
import logging
import re

from ml import job, sms
from ml import url as url_mod

log = logging.getLogger(__name__)
ORDER = {"Low": 0, "Medium": 1, "High": 2}
MAX_LINKS = 3
TLDS = ("com|in|org|net|xyz|top|club|click|link|buzz|icu|info|online|site|live|me|co|io|ly|gl|app|"
        "tk|ml|ga|cf|gq|work|shop|store|vip")
LINK_RE = re.compile(
    r"(?:https?://|www\.|upi://)[^\s<>\"'\])]+"                       # explicit links
    r"|(?<![@\w.\-/])(?:[a-z0-9\-]+\.)+(?:" + TLDS + r")(?![a-z0-9\-])(?:/[^\s<>\"'\])]*)?",  # bare domains
    re.I)
RECS = {"job": job.RECOMMENDATION, "sms": sms.RECOMMENDATION}


def extract_links(text):
    seen, out = set(), []
    for m in LINK_RE.finditer(text):
        link = m.group(0).rstrip(".,;:!?")
        if link.lower() not in seen:
            seen.add(link.lower())
            out.append(link)
    return out


def apply(res, text, module):
    found = extract_links(text)
    rows = []
    for link in found[:MAX_LINKS]:
        try:
            r = url_mod.analyze(link)
        except ValueError:
            continue
        except Exception:                      # e.g. URL model not trained: text result must still work
            log.exception("link scan failed for %s", link[:60])
            continue
        shown = re.sub(r"\d{4,}", "XXXX", link) if module == "sms" else link   # same masking as stored text
        rows.append({"url": shown[:200], "kind": r.get("kind", "URL"), "level": r["level"],
                     "risk": r["risk"], "label": r["label"], "flags": r["flags"][:4]})
    if not rows:
        return res
    res["links"] = rows
    res["links_skipped"] = max(0, len(found) - MAX_LINKS)
    res["text_level"] = res["level"]
    flags = res.setdefault("flags", [])
    for r in rows:
        if r["level"] != "Low":
            flags.append(f"A link inside this text is rated {r['level']}: {r['url'][:60]}")
    worst = max((r["level"] for r in rows), key=ORDER.get)
    if ORDER[worst] > ORDER[res["level"]]:
        res["label"] = f"Raised to {worst} because a link inside it looks risky (the text alone said {res['level']})"
        res["level"] = worst
        res["recommendation"] = RECS[module][worst]
    res["score_note"] = (res.get("score_note", "") +
                         " The overall level also counts links found inside the text; the percentage is still "
                         "the text model's estimate only.").strip()
    return res
