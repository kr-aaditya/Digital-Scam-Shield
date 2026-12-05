# AI Digital Scam Shield

A small web app that checks three kinds of things people get scammed with in India: **job and internship offers**, **links and UPI QR codes**, and **SMS / WhatsApp-style messages**. You paste something (or upload a QR image), and it tells you how risky it looks and why.

This is my college mini project. I'm Aaditya Kumar, and I built it with Python, Flask and scikit-learn. [Add your college, department, year and guide's name here.]

> It is a screening aid, not a verdict. It can be wrong, and the "Limitations" section below says where.

## Why I made this

Almost everyone I know has received a "you've won a prize" text, a fake internship that asks for a registration fee, or a QR code that is supposed to send you money but actually takes it. Most free tools check only one of these. I wanted one place where all three could be checked, and one that explains its answer instead of just printing a number.

## What it does

- **Fake job / internship detector.** A text model trained on a public set of real and fraudulent job postings.
- **URL / QR / UPI scanner.** Decodes a QR image, then checks a web link with a URL model plus some rules. UPI payment QR codes (`upi://pay?...`) are checked with rules only, since the model never saw that format.
- **SMS / phishing text analyzer.** A text model plus rules for things like "share your OTP", "your KYC will be blocked", or "call this mobile number".
- **Smart scan.** One box that guesses which checker to use. You can override it.
- **Links inside text.** If an SMS or a job post contains a link, that link is checked too, and the overall level is the highest of the text and its links.
- **Word highlighting.** The result page shows your own text with the words the model leaned on marked in red (and green for words that looked genuine).
- **Dashboard.** Login, history, risk counts, search and filters.
- **PDF report** for any check, plus a dark mode toggle.

## How it works, in short

```
Browser -> Flask route -> ML module (+ rules) -> SQLite -> Jinja template -> Browser
```

1. The user pastes text or uploads a QR image.
2. `app.py` picks a module (or `ml/detect.py` guesses it in Smart scan).
3. The module loads its saved model from `ml/<name>_model/<name>_bundle.joblib` and returns a score, a level (Low / Medium / High), red flags and advice.
4. For SMS and job text, `ml/fusion.py` finds links and sends them to the URL module.
5. The result is saved in the database and shown on the result page.

For SMS and URL checks, the final level is the **higher of the model's level and the rules' level**, and the page says which one decided.

## Tech stack

Python 3.13, Flask, Flask-Login, Flask-WTF (CSRF), Flask-SQLAlchemy with SQLite, scikit-learn, joblib, Pillow, OpenCV (QR decoding), ReportLab (PDF), and Bootstrap 5 for the front end.

## Project structure

```
fraud_shield/
├── app.py                 routes and the shared check pipeline
├── models.py              User and Check tables
├── report_pdf.py          builds the PDF report
├── train_job.py           trains and saves the job model
├── train_sms.py           trains and saves the SMS model
├── train_url.py           trains and saves the URL model
├── model_comparison*.csv  results of the models I compared
├── data/                  datasets (CSV files)
├── ml/
│   ├── job.py, sms.py, url.py     load a model and score text
│   ├── *_text.py                  text cleaning shared by training and the app
│   ├── url_lists.py               brand, shortener and TLD lists
│   ├── fusion.py                  checks links found inside text
│   ├── explain.py                 word highlighting
│   ├── detect.py                  Smart scan auto-detect
│   └── *_model/                   saved .joblib bundles
├── templates/             Jinja pages
├── static/                style.css and app.js
└── instance/              SQLite database (created on first run)
```

## Running it

You need Python 3.13 (older 3.x versions probably work too, I only tested 3.13).

```bash
# 1. get the code and install the libraries
pip install -r requirements.txt

# 2. train the three models (once; skip if the .joblib files already exist)
python train_job.py
python train_sms.py
python train_url.py

# 3. start the app
python app.py
```

Then open <http://127.0.0.1:5000>, register an account and try a check. The database is created automatically the first time you run the app.

Optional environment variables:

| Variable | What it does |
|---|---|
| `SECRET_KEY` | Flask secret key. The default is only for development, so set your own if you ever deploy this. |
| `FLASK_DEBUG=1` | Turns on Flask's debug mode. |

If you upgrade scikit-learn and see a "trained with a different version" warning, just re-run the `train_*.py` scripts.

## Pages

| URL | What it is |
|---|---|
| `/` | Home |
| `/scan` | Smart scan (auto-detect) |
| `/check/job`, `/check/url`, `/check/sms` | One checker each |
| `/result/<id>` | Result page for a saved check |
| `/result/<id>/report.pdf` | PDF report |
| `/profile` | Dashboard and history |
| `/signup`, `/login` | Accounts |

## Data and models

| Module | Data | Model |
|---|---|---|
| Job | EMSCAD fake job postings (English, about 5% fraud) | Text model (TF-IDF + a linear classifier) |
| SMS | 2011 SMS Spam Collection | Text model, plus my own rules |
| URL | PhishTank-era phishing URL list | URL text and feature model, plus my own rules |

I compared several algorithms for each task and kept the best one. The numbers are in the `model_comparison*.csv` files. 
**Job model results** (5-fold cross-validation on the training set, then a held-out test set):

| Model | CV F1 (mean ± std) | Test accuracy | Test precision | Test recall | Test F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.6844 ± 0.0154 | 0.9656 | 0.5833 | 0.8380 | 0.6879 |
| Random Forest | 0.5764 ± 0.0287 | 0.9755 | 0.9710 | 0.4718 | 0.6351 |
| **Linear SVM** | **0.7659 ± 0.0117** | 0.9809 | 0.7887 | 0.7887 | **0.7887** |

Only about 5% of the postings are fraudulent, so accuracy looks high for every model. I chose by F1 instead. Random Forest has the best precision but misses more than half of the fake jobs (recall 0.47), while Logistic Regression catches the most (recall 0.84) but raises many false alarms (precision 0.58). Linear SVM gave the best balance.

The URL model was tested on hosts it had never seen, and the F1 on that test was about 0.92.
**SMS model results** (5-fold cross-validation, then a held-out test set):

| Model | CV F1 (mean ± std) | Test accuracy | Test precision | Test recall | Test F1 |
|---|---|---|---|---|---|
| Multinomial Naive Bayes | 0.8599 ± 0.0261 | 0.9646 | 1.0000 | 0.6949 | 0.8200 |
| Logistic Regression | 0.9284 ± 0.0163 | 0.9735 | 0.8957 | 0.8729 | 0.8841 |
| Random Forest | 0.9060 ± 0.0167 | 0.9735 | 0.9892 | 0.7797 | 0.8720 |
| **Linear SVM** | **0.9366 ± 0.0095** | 0.9784 | 0.9286 | 0.8814 | **0.9043** |

Spam is only a small share of this dataset, so I compared models on F1 rather than accuracy. Naive Bayes never flagged a normal message as spam (precision 1.0) but missed about 30% of the spam. Random Forest was similar. Linear SVM had the best F1 and the most stable cross-validation score (lowest spread), so it was the one I kept. These scores are on the 2011 SMS Spam Collection, so they say little about modern Indian bank or UPI phishing. That gap is why the app adds its own rule checks.

**URL model results** (5-fold cross-validation):

| Model | CV F1 (mean ± std) |
|---|---|
| Logistic Regression | 0.8239 ± 0.0070 |
| Linear SVM | 0.8235 ± 0.0023 |
| Random Forest | 0.8096 ± 0.0066 |

The top two models are essentially tied (a difference of 0.0004 is well within the noise), and Random Forest was slightly behind. On a separate test of hosts the model had never seen, the saved model scored an F1 of about 0.92.

## Things that went wrong (and what I changed)

- **Genuine bank OTP messages scored about 95% spam.** In the 2011 UK data, long numbers usually mean premium-rate spam, so the model learned "number = spam". I changed the cleaning so only digit strings of 7 or more become a number token, since OTPs are 4 to 6 digits.
- **Bare domains like `example.com` gave too many false alarms** (about 21% on unseen hosts). So for a bare domain I don't show a percentage at all, and the rules decide.
- **Real bank transaction alerts also looked like spam to the SMS model.** For messages that look like a transaction alert, I show no percentage and use the rules only.

That is why some history rows show "rules" instead of a percentage. It is on purpose, not a bug.

## Privacy and security

- Passwords are hashed, never stored as plain text.
- Every form has CSRF protection.
- Each user can only open their own results and reports.
- Uploads are limited to 2 MB.
- For SMS checks, long digit runs (OTPs, account numbers) are replaced with `XXXX` before anything is saved. Please still blank out OTPs before pasting.

## Limitations

I would rather say these here than have someone find them later.

- The SMS model was trained on 2011 UK and Singapore spam, so on its own it does not recognise modern Indian bank, KYC or UPI phishing. The rules cover some of that gap, but they are my own heuristics and are not validated on data.
- The brand, shortener and TLD lists in `ml/url_lists.py` are small and incomplete. A real domain that is not on a list can trigger a false alarm.
- The URL checker looks only at the text of the address. It does not check website age, reputation or what the page actually contains.
- The job model only understands English and was trained on postings from one dataset.
- A percentage is the model's estimate, not the real-world chance of fraud. The datasets contain far more scams than real life does.
- The UPI check cannot tell who owns the payee account. A QR code in a shop can also be a sticker pasted over the real one, which no software can see.
- Smart scan's auto-detect is simple keyword rules, so it can guess wrong. That is why there is a manual override.
- Everything here is a screening aid. If something feels wrong, verify through the official app or website. If money is lost, call **1930** and file a report at cybercrime.gov.in.

## Ideas for later

- A page that charts the model comparison results
- Hindi and Hinglish message testing
- A "report this scam" table so users can flag links and numbers
- A small JSON API (`/api/check`) so a browser extension or WhatsApp bot could use it
- Checking domain age and reputation for links

## Credits

Datasets: EMSCAD (fake job postings), the SMS Spam Collection, and a public phishing URL list. Built with Flask, scikit-learn, Bootstrap, Bootstrap Icons and ReportLab. [Add your guide's name and anyone else you want to thank.]