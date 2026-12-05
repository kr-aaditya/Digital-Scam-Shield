"""SMS text preparation shared by train_sms.py AND the web app.

Change vs your original clean_text: long-number token now needs 7+ digits (was 5+).
Reason: a 6-digit OTP matched the old rule and genuine bank OTP SMS scored ~95% spam,
because in the 2011 UK data long numbers are premium-rate spam numbers.
Cost: 5-digit spam short codes ("text WIN to 87121") are no longer tokenised.
"""
import re


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " urltoken ", text)   # links -> token
    text = re.sub(r"\b\d{7,}\b", " numtoken ", text)         # phone-number-length digit strings
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()
