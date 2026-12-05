"""Hand-made lists used by the URL/QR module. They are SMALL, INCOMPLETE and have not
been validated against an official source: a real-but-unlisted domain can trigger a
false alarm. Treat them as heuristics, not as ground truth."""

# brand keyword -> registered domains that really belong to that brand
BRANDS = {
    "paytm": {"paytm.com", "paytmbank.com", "paytmmall.com"},
    "phonepe": {"phonepe.com"},
    "sbi": {"sbi.co.in", "onlinesbi.com", "onlinesbi.sbi", "sbicard.com", "sbilife.co.in", "sbimf.com"},
    "hdfc": {"hdfcbank.com", "hdfc.com", "hdfcsec.com", "hdfclife.com", "hdfcergo.com", "hdfcfund.com"},
    "icici": {"icicibank.com", "icicidirect.com", "iciciprulife.com", "icicilombard.com", "icicipruamc.com"},
    "axis": {"axisbank.com", "axismf.com", "axisdirect.in"},
    "kotak": {"kotak.com", "kotakbank.com"},
    "pnb": {"pnbindia.in"},
    "irctc": {"irctc.co.in", "irctc.com"},
    "amazon": {"amazon.com", "amazon.in", "amazon.co.uk", "amazon.de", "amazon.ae", "amazon.sg", "amzn.in"},
    "flipkart": {"flipkart.com"},
    "paypal": {"paypal.com"},
    "whatsapp": {"whatsapp.com", "whatsapp.net"},
    "netflix": {"netflix.com"},
    "apple": {"apple.com", "icloud.com"},
    "microsoft": {"microsoft.com", "live.com", "office.com", "microsoftonline.com"},
    "jio": {"jio.com"},
    "airtel": {"airtel.in", "airtel.com"},
    "uidai": {"uidai.gov.in"},
    "incometax": {"incometax.gov.in", "incometaxindia.gov.in"},
}
OTHER_TRUSTED = {"google.com", "google.co.in", "gmail.com", "youtube.com", "facebook.com",
                 "instagram.com", "linkedin.com", "wikipedia.org", "india.gov.in", "npci.org.in",
                 "rbi.org.in", "digilocker.gov.in", "umang.gov.in", "bhimupi.org.in", "bsnl.co.in"}
TRUSTED_DOMAINS = sorted(set().union(*BRANDS.values()) | OTHER_TRUSTED)

SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "cutt.ly", "rb.gy", "is.gd", "shorturl.at",
              "tiny.cc", "ow.ly", "bit.do", "buff.ly", "rebrand.ly", "t.ly", "s.id"}
SUSPICIOUS_TLDS = {"xyz", "top", "club", "click", "link", "buzz", "icu", "cyou", "tk", "ml", "cf",
                   "ga", "gq", "work", "rest", "monster", "live", "online", "site", "fit", "loan"}
SECOND_LEVEL = {"co.in", "gov.in", "nic.in", "ac.in", "org.in", "net.in", "res.in", "edu.in",
                "co.uk", "org.uk", "com.au", "co.jp", "com.br", "co.za", "com.sg"}
UPI_HANDLES = {"oksbi", "okhdfcbank", "okicici", "okaxis", "ybl", "ibl", "axl", "paytm", "upi", "sbi",
               "hdfcbank", "icici", "axisbank", "apl", "pthdfc", "ptaxis", "ptyes", "freecharge",
               "airtel", "jio", "kotak", "yesbank", "idfcbank", "indus", "pnb", "boi", "cnrb",
               "unionbank", "okbizaxis", "fbl", "ikwik", "postbank", "aubank", "rbl", "federal"}
