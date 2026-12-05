"""Highlights, inside the user's own text, the words the model leaned on.

`up`   = words that pushed the score toward scam   (red)
`down` = words that pushed it toward genuine       (green)
`links`= link rows from ml/fusion.py               (orange underline)
Terms come from the model's own coefficients, so this is real model output, not a rule.
"""
import re

from markupsafe import Markup, escape

# tokens that clean_text() in ml/sms_text.py invents; map them back to what they replaced
SPECIAL = {"urltoken": r"(?:https?://|www\.)\S+", "numtoken": r"\d{7,}"}


def _pattern(term):
    words = str(term).split()
    if not words:
        return None
    body = r"[^A-Za-z]+".join(SPECIAL.get(w, re.escape(w)) for w in words)
    return r"(?<![A-Za-z])" + body + r"(?![A-Za-z])"


def highlight(text, up=None, down=None, links=None):
    text = str(text or "")
    spans = []
    for terms, cls in ((up or [], "hl-up"), (down or [], "hl-down")):
        for t in terms:
            p = _pattern(t)
            if p:
                spans += [(m.start(), m.end(), cls) for m in re.finditer(p, text, re.I)]
    for row in links or []:
        u = row.get("url") if isinstance(row, dict) else None
        if u:
            spans += [(m.start(), m.end(), "hl-link") for m in re.finditer(re.escape(u), text, re.I)]
    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    out, pos = [], 0
    for s, e, cls in spans:
        if s < pos:
            continue
        out.append(escape(text[pos:s]))
        out.append(Markup('<mark class="%s">%s</mark>') % (cls, text[s:e]))
        pos = e
    out.append(escape(text[pos:]))
    return Markup("").join(out)
