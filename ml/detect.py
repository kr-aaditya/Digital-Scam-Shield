"""Smart box: decide which module should check a pasted text. Simple, explainable rules."""
import re

JOB_WORDS = re.compile(r"\b(job|jobs|hiring|vacancy|position|salary|ctc|lpa|resume|cv|interview|internship|"
                       r"intern|recruit\w*|apply|applicant|candidate|work from home|wfh|role|stipend|"
                       r"offer letter|employee|joining)\b", re.I)
URLISH = re.compile(r"^(?:https?://|www\.)\S+$|^[a-z0-9\-]+(?:\.[a-z0-9\-]+)+(?:/\S*)?$", re.I)
LABEL = {"job": "Fake Job / Internship", "url": "URL / QR / UPI", "sms": "SMS / Phishing Text"}


def detect(text, has_image=False):
    """Returns 'job' | 'url' | 'sms', or None if there is nothing to check.
    Keep in sync with detect() in static/app.js (the live badge)."""
    t = (text or "").strip()
    if has_image:
        return "url"                                   # an uploaded image is always a QR code
    if not t:
        return None
    if t.lower().startswith("upi:"):
        return "url"
    if not re.search(r"\s", t) and URLISH.match(t):    # one token that looks like a link
        return "url"
    distinct = {m.group(0).lower() for m in JOB_WORDS.finditer(t)}
    if len(distinct) >= 2 and len(t.split()) >= 20:    # job.py needs 20+ words anyway
        return "job"
    return "sms"
