"""URL preparation shared by train_url.py AND the web app (pickled by reference)."""
import re
import numpy as np
from scipy.sparse import csr_matrix

from ml.url_lists import SECOND_LEVEL

IP_RE = re.compile(r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}")
KW_RE = re.compile(r"(verify|secure|account|update|login|bank|confirm|signin|webscr)")


def normalize_url(url):
    """Strip the scheme. 99.9% of dataset URLs have none, so the model must never see one."""
    return re.sub(r"^https?://", "", str(url).strip())


def host_of(n):
    h = n.split("/")[0].split("?")[0].split("#")[0].lower()
    return h.split("@")[-1].split(":")[0]


def registered_domain(host):
    labels = host.split(".")
    if len(labels) <= 2:
        return host
    if ".".join(labels[-2:]) in SECOND_LEVEL:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


def _feat(u):
    u = u.lower()
    # same 7 features as the original app_1.py, but scaled to 0-1 so they do not
    # dominate the TF-IDF values (an unscaled length of ~100 does)
    return [1.0 if IP_RE.search(u) else 0.0, min(len(u), 200) / 200, min(u.count("."), 10) / 10,
            min(u.count("-"), 10) / 10, float(min(u.count("@"), 1)),
            1.0 if "https" in u else 0.0, 1.0 if KW_RE.search(u) else 0.0]


def manual_features(urls):
    return csr_matrix(np.array([_feat(u) for u in urls]))
