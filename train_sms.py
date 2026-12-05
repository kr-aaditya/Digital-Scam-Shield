"""Train the SMS/Phishing text model.  Run from the project root:

    python train_sms.py            (needs data/sms_spam.csv, the SMS Spam Collection)

Same pipeline as your original train.py, plus (each fixes a weakness found in review):
  * duplicate messages are dropped BEFORE the split (no train/test leakage)
  * the best model is chosen by 5-fold CV on the training set, NOT on the test set
  * the winner is calibrated so the risk % is a probability
  * everything the app needs is saved in ONE file: ml/sms_model/sms_bundle.joblib
"""
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from ml.sms_text import clean_text

BANDS = (0.10, 0.50)   # fixed in advance: Low < 0.10 <= Medium < 0.50 <= High
SEED = 42


def make_vectorizer():
    return TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=(1, 2), min_df=2)


def make_models():
    return {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED),
        "Linear SVM": LinearSVC(class_weight="balanced", max_iter=5000),
    }


df = pd.read_csv("data/sms_spam.csv", encoding="latin-1").iloc[:, :2]
df.columns = ["label", "message"]
df = df.dropna(subset=["message"])
df["target"] = df["label"].map({"ham": 0, "spam": 1})
n_raw = len(df)
df["clean_text"] = df["message"].apply(clean_text)
conflict = df.groupby("clean_text").target.nunique().gt(1).sum()
df = df.drop_duplicates("clean_text").reset_index(drop=True)
print(f"Rows: {n_raw} -> {len(df)} after removing duplicates ({conflict} duplicate texts had conflicting labels)")

Xtr, Xte, ytr, yte = train_test_split(df.clean_text, df.target, test_size=0.2,
                                      random_state=SEED, stratify=df.target)
print(f"Train {len(Xtr)} (spam {int(ytr.sum())}) | Test {len(Xte)} (spam {int(yte.sum())})")

skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
cv = {}
for name, m in make_models().items():
    s = cross_val_score(Pipeline([("tfidf", make_vectorizer()), ("clf", m)]), Xtr, ytr,
                        cv=skf, scoring="f1", n_jobs=-1)
    cv[name] = (s.mean(), s.std())
    print(f"CV F1  {name:24s} {s.mean():.3f} +/- {s.std():.3f}")
best = max(cv, key=lambda k: cv[k][0])
print(">>> Selected by CV:", best)

vec = make_vectorizer()
A, B = vec.fit_transform(Xtr), vec.transform(Xte)
rows = []
for name, m in make_models().items():
    p = m.fit(A, ytr).predict(B)
    rows.append([name, cv[name][0], cv[name][1], accuracy_score(yte, p),
                 precision_score(yte, p), recall_score(yte, p), f1_score(yte, p)])
pd.DataFrame(rows, columns=["Model", "CV_F1_mean", "CV_F1_std", "Test_Accuracy",
                            "Test_Precision", "Test_Recall", "Test_F1"]).round(4)\
    .to_csv("model_comparison_sms.csv", index=False)

cal = CalibratedClassifierCV(make_models()[best], method="sigmoid", cv=5).fit(A, ytr)
proba = cal.predict_proba(B)[:, 1]
pred = (proba >= 0.5).astype(int)
test = dict(accuracy=accuracy_score(yte, pred), precision=precision_score(yte, pred),
            recall=recall_score(yte, pred), f1=f1_score(yte, pred),
            brier=brier_score_loss(yte, proba))
print("Calibrated model on test:", {k: round(v, 3) for k, v in test.items()})
band = np.where(proba < BANDS[0], "Low", np.where(proba < BANDS[1], "Medium", "High"))
print("\nTest-set breakdown by risk band (bands fixed before looking):")
print(pd.crosstab(band, yte.map({0: "ham", 1: "spam"})).reindex(["Low", "Medium", "High"]))


def _est(c):
    return getattr(c, "estimator", None) or getattr(c, "base_estimator")


coefs = []
for c in cal.calibrated_classifiers_:
    e = _est(c)
    if hasattr(e, "coef_"):
        coefs.append(e.coef_[0])
    elif hasattr(e, "feature_log_prob_"):          # Naive Bayes: log-odds per word
        coefs.append(e.feature_log_prob_[1] - e.feature_log_prob_[0])
coef = np.mean(coefs, axis=0) if coefs else None

joblib.dump(dict(model=cal, vectorizer=vec, coef=coef, bands=BANDS, best=best,
                 sklearn_version=sklearn.__version__, test=test),
            "ml/sms_model/sms_bundle.joblib")
print("\nSaved ml/sms_model/sms_bundle.joblib and model_comparison_sms.csv")
