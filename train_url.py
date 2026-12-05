"""Train the URL/QR-link model.  Run from the project root:   python train_url.py
Needs data/phishing_urls.csv (columns URL,Label with good/bad).

Differences from the original (each fixes a weakness found in review):
  * duplicates (after stripping the scheme) and label conflicts are removed
  * the split is by HOST (domain-disjoint): the old random split put thousands of
    en.wikipedia.org / googlegroups URLs on both sides, which inflates the score
  * the ~2,000 synthetic "good" examples are added to TRAIN ONLY, never to test
  * model chosen by 3-fold host-grouped CV on train (not on the test set)
  * winner calibrated (Platt) -> the % is a probability FOR A 50/50 TRAINING PRIOR
  * STYLE-BIAS FIX: bare domains are 20x more common among bad URLs (2.84% vs 0.14%), so the
    model learned "no path = phishing" and flagged 98% of unseen legit domains. Fix: add
    bare-host versions of the dataset's own hosts for BOTH classes (train hosts only, hosts
    that appear in both classes dropped, hand-built check lists excluded), 15,000 per class
  * handcrafted features scaled to 0-1
  * extra honest checks: prevalence-adjusted precision, random-split score, and a
    tiny hand-built set of unseen legit bare domains + lookalike phishing domains
"""
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

from ml.url_lists import TRUSTED_DOMAINS
from ml.url_text import host_of, manual_features, normalize_url, registered_domain

SEED, BANDS, PER_CLASS, CV_ROWS = 42, (0.10, 0.50), 40000, 12000

# hand-built, TINY, for a sanity check only (not a benchmark)
HELD_OUT_LEGIT = ["bbc.com", "github.com", "stackoverflow.com", "zomato.com", "swiggy.com", "myntra.com",
    "nykaa.com", "bigbasket.com", "makemytrip.com", "olx.in", "hotstar.com", "spotify.com", "zoom.us",
    "medium.com", "quora.com", "reddit.com", "nytimes.com", "theguardian.com", "ndtv.com", "thehindu.com",
    "cleartrip.com", "goibibo.com", "policybazaar.com", "zerodha.com", "groww.in", "bookmyshow.com",
    "olacabs.com", "uber.com", "tcs.com", "infosys.com", "wipro.com", "nptel.ac.in", "vtu.ac.in",
    "bmsit.ac.in", "coursera.org", "udemy.com", "python.org", "mozilla.org", "cred.club", "dominos.co.in"]
LOOKALIKES = ["paytm-kyc-update.xyz", "sbi-netbanking-secure.top", "hdfc-rewards-claim.click",
    "icici-login-verify.tk", "amazon-gift-offer.ml", "flipkart-bigsale-winner.cf", "irctc-refund-claim.ga",
    "phonepe-cashback-reward.buzz", "gpay-verify-account.icu", "axisbank-kyc.online", "upi-refund-center.live",
    "income-tax-refund-gov.club", "aadhaar-update-now.work", "jio-recharge-free.rest", "airtel-offer-claim.xyz",
    "secure-paypal-login.tk", "netflix-billing-update.ml", "apple-id-locked.top", "microsoft-support-alert.click",
    "whatsapp-gold-download.xyz", "sbi-yono-update.icu", "paytm-wallet-unblock.top", "hdfc-netbanking-login.tk",
    "kotak-credit-limit.click", "pnb-account-suspended.ml", "amazon-order-refund.cf", "bank-otp-verify.xyz",
    "free-recharge-jio.tk", "kyc-expire-today.top", "upi-cashback-claim.icu"]


def make_feats():
    return FeatureUnion([("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=10000, min_df=2)),
                         ("man", FunctionTransformer(manual_features))])


def make_models():
    return {"Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
            "Linear SVM": LinearSVC(class_weight="balanced", max_iter=5000),
            "Random Forest": RandomForestClassifier(n_estimators=60, class_weight="balanced", random_state=SEED)}


df = pd.read_csv("data/phishing_urls.csv")
df.columns = ["URL", "Label"]
df = df.dropna()
df["n"] = df.URL.map(normalize_url)
df = df[df.n.str.len() > 0]
n_raw = len(df)
nconf = df.groupby("n").Label.nunique()
conflict = set(nconf[nconf > 1].index)
df = df[~df.n.isin(conflict)].drop_duplicates("n").copy()
df["y"] = (df.Label == "bad").astype(int)
df["host"] = df.n.map(host_of)
prev = df.y.mean()
print(f"Rows {n_raw} -> {len(df)} after dedupe ({len(conflict)} conflicting URLs dropped). Bad share {prev:.3f}")

s = pd.concat([df[df.y == 0].sample(PER_CLASS, random_state=SEED),
               df[df.y == 1].sample(PER_CLASS, random_state=SEED)]).reset_index(drop=True)
tr_i, te_i = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(s, s.y, groups=s.host))
train, test = s.iloc[tr_i], s.iloc[te_i]
print(f"Train {len(train)} (bad {int(train.y.sum())}) | Test {len(test)} (bad {int(test.y.sum())}) | shared hosts: "
      f"{len(set(train.host) & set(test.host))}")

rng = np.random.RandomState(SEED)
PATHS = ["", "/", "/login", "/pay", "/account", "/help", "/support", "/about", "/contact", "/offers",
         "/apps", "/privacy", "/careers", "/faq", "/downloads", "/online", "/services"]
pool = [f"{p}{d}{x}" for d in TRUSTED_DOMAINS for p in ("", "www.") for x in PATHS]
syn = list(rng.choice(pool, size=min(2000, len(pool)), replace=False))
tr = pd.concat([train[["n", "y", "host"]], pd.DataFrame({"n": syn, "y": 0, "host": [host_of(x) for x in syn]})],
               ignore_index=True)
# bare-host augmentation (host inherits the label of its URLs; hosts seen in both classes dropped)
hc = df.groupby("host").y.nunique()
mixed = set(hc[hc > 1].index)
held = {registered_domain(host_of(d)) for d in HELD_OUT_LEGIT + LOOKALIKES}
hosts = df.drop_duplicates("host")
hosts = hosts[~hosts.host.isin(set(test.host) | mixed) & ~hosts.host.map(registered_domain).isin(held)
              & (hosts.host.str.len() > 3) & hosts.host.str.contains(r"\.")]
bare = pd.concat([hosts[hosts.y == c].sample(15000, random_state=SEED) for c in (0, 1)])
bare = pd.DataFrame({"n": bare.host.values, "y": bare.y.values, "host": bare.host.values})
tth = test.drop_duplicates("host")
tth = tth[~tth.host.isin(mixed) & tth.host.str.contains(r"\.")]
bare_test = pd.DataFrame({"n": tth.host.values, "y": tth.y.values})
tr = pd.concat([tr, bare], ignore_index=True)
print(f"Added {len(bare)} bare-host rows (15000 per class). Bare-host TEST set: {len(bare_test)} unseen hosts")
print(f"Added {len(syn)} synthetic 'good' rows from {len(TRUSTED_DOMAINS)} domains to TRAIN only")

sub = tr.sample(CV_ROWS, random_state=SEED)
cv = {}
for name, m in make_models().items():
    sc = cross_val_score(Pipeline([("f", make_feats()), ("clf", m)]), sub.n, sub.y, groups=sub.host,
                         cv=GroupKFold(3), scoring="f1")
    cv[name] = (sc.mean(), sc.std())
    print(f"CV F1 (host-grouped, {CV_ROWS} rows) {name:20s} {sc.mean():.3f} +/- {sc.std():.3f}", flush=True)
best = max(cv, key=lambda k: cv[k][0])
print(">>> Selected by CV:", best)
pd.DataFrame([[k, *v] for k, v in cv.items()], columns=["Model", "CV_F1_mean", "CV_F1_std"]).round(4)\
    .to_csv("model_comparison_url.csv", index=False)

fit = tr if best != "Random Forest" else tr.sample(30000, random_state=SEED)
feats = make_feats().fit(fit.n)
cal = CalibratedClassifierCV(make_models()[best], method="sigmoid", cv=3).fit(feats.transform(fit.n), fit.y)
proba = cal.predict_proba(feats.transform(test.n))[:, 1]
pred = (proba >= 0.5).astype(int)
t = dict(accuracy=accuracy_score(test.y, pred), precision=precision_score(test.y, pred),
         recall=recall_score(test.y, pred), f1=f1_score(test.y, pred), brier=brier_score_loss(test.y, proba))
print("Calibrated model, HOST-DISJOINT test:", {k: round(v, 3) for k, v in t.items()})
tn = ((pred == 0) & (test.y == 0)).sum(); fp = ((pred == 1) & (test.y == 0)).sum()
tpr, fpr = t["recall"], fp / (fp + tn)
adj = tpr * prev / (tpr * prev + fpr * (1 - prev))
print(f"False-positive rate on good URLs: {fpr:.3f}. Precision if only {prev:.1%} of URLs were bad: {adj:.3f}")
band = np.where(proba < BANDS[0], "Low", np.where(proba < BANDS[1], "Medium", "High"))
print(pd.crosstab(band, test.y.map({0: "good", 1: "bad"})).reindex(["Low", "Medium", "High"]))

pbt = cal.predict_proba(feats.transform(bare_test.n))[:, 1] >= 0.5
print(f"BARE-HOST test (unseen hosts, n={len(bare_test)}): precision {precision_score(bare_test.y, pbt):.3f} "
      f"recall {recall_score(bare_test.y, pbt):.3f} F1 {f1_score(bare_test.y, pbt):.3f} "
      f"false-positive rate {((pbt == 1) & (bare_test.y == 0)).sum() / (bare_test.y == 0).sum():.3f}")
tr2, te2 = train_test_split(s, test_size=0.2, stratify=s.y, random_state=SEED)
tr2 = tr2 if best != "Random Forest" else tr2.sample(30000, random_state=SEED)
f2 = make_feats().fit(tr2.n)
p2 = make_models()[best].fit(f2.transform(tr2.n), tr2.y).predict(f2.transform(te2.n))
print(f"For comparison, RANDOM split (hosts shared) F1 = {f1_score(te2.y, p2):.3f} vs host-disjoint {t['f1']:.3f}")


def prob(urls):
    return cal.predict_proba(feats.transform([normalize_url(u) for u in urls]))[:, 1]


pl, pb = prob(HELD_OUT_LEGIT), prob(LOOKALIKES)
print(f"\nUnseen LEGIT bare domains (n={len(pl)}): >=Medium {np.mean(pl >= .10):.0%}, High {np.mean(pl >= .50):.0%}")
print("  flagged High:", [d for d, p in zip(HELD_OUT_LEGIT, pl) if p >= .5])
print(f"LOOKALIKE phishing domains (n={len(pb)}): >=Medium {np.mean(pb >= .10):.0%}, High {np.mean(pb >= .50):.0%}")
print("  missed (<Medium):", [d for d, p in zip(LOOKALIKES, pb) if p < .10])
chk = ["twitter.com", "bit.ly", "google.com", "paytm.com/pay", "en.wikipedia.org/wiki/Python", "https://www.google.com"]
print("Spot checks:", {u: round(float(p), 3) for u, p in zip(chk, prob(chk))})

joblib.dump(dict(feats=feats, model=cal, bands=BANDS, best=best, sklearn_version=sklearn.__version__, test=t),
            "ml/url_model/url_bundle.joblib")
print("\nSaved ml/url_model/url_bundle.joblib and model_comparison_url.csv")
