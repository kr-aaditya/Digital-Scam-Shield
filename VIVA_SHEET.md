# Viva sheet: honest numbers, changes, and likely questions

All numbers below were produced by running the code in this project on the real files (job and URL: host-disjoint or de-duplicated test sets).

## 0. Headline: your original scores were inflated
| Module | Original claim | Honest number | Why it dropped |
|---|---|---|---|
| Job | F1 0.83 (Linear SVM) | calibrated test **F1 0.776** (P 0.898, R 0.683) | duplicate postings leaked into test; model chosen on the test set |
| SMS | F1 0.96 | **F1 0.902** (P 0.953, R 0.856), 118 spam in test | duplicates (5,572 -> 5,089); selection on test set |
| URL/QR | F1 0.943 | **F1 0.916** on unseen hosts; only **F1 0.77** on unseen bare domains | random split shared hosts; bare-domain bias |

## 1. Job module
Changes: shared clean_text; HTML entities removed; duplicates dropped BEFORE split (17,880 -> 15,720); model chosen by 5-fold CV on train (LR 0.686, RF 0.699, Linear SVM 0.767); winner calibrated (Platt); bands Low <10%, Medium 10-50%, High >=50% fixed in advance.
Test by band: Low 16 fraud / 2,890 genuine; Medium 29 / 101; High 97 / 11. So "High" is right ~90% of the time but 11% of fraud sits in "Low".
Limits: model memorised specific scam campaigns (top words "aptitude staffing", "vam systems"); `no`/`not` removed as stop words; empty company_profile (68% of fraud vs 16% genuine) is erased by fillna; EMSCAD is English, ~5% fraud.

## 2. SMS module
Changes: duplicates dropped (5,572 -> 5,089); CV selection (NB 0.860, LR 0.928, RF 0.938, SVM 0.937: the top three are a tie within noise); calibration; long-number token now needs 7+ digits (was 5+).
Why 7+: a genuine bank OTP scored ~95% spam because 6-digit codes matched the rule and long numbers are premium-rate spam numbers in 2011 UK data. Cost measured on a public copy of the dataset: F1 0.929 -> 0.915 (5-digit spam short codes lose their signal).
Test by band: Low 870 ham / 7 spam; Medium 25 / 10; High 5 / 101.
Rule layer (our own, unvalidated): OTP/PIN/CVV request (with "do not share" negation), APK install, block-threat + link, link, urgency, prize, refund/fee. Overall level = max(model, rules) and the page says which decided.
Limits: 2011 UK/Singapore data cannot recognise modern Indian bank phishing; genuine delivery notices with links score ~95%; Random Forest has no word weights (so no word chips).

## 3. URL / QR module (rebuilt: your URL train.py and url_model.pkl were not in the upload)
What was reconstructed from your README and vectorizer: char TF-IDF (3-5 grams, 10,000 features, min_df 2), the same 7 handcrafted features (now scaled 0-1), 40,000 per class, scheme stripped. NOT yours: the trusted-domain list (68 domains, written by me, in ml/url_lists.py) and RF size (60 trees).
Data facts: 549,846 rows -> 507,685 after de-duplication; bad share is 22.5%, not 28.5%. One host (en.wikipedia.org) has 13,207 good URLs; one googlegroups campaign has 1,379 bad ones; twitter.com and bit.ly are labelled bad (noise).
Changes: split by HOST (0 shared hosts); synthetic good rows (2,000) in train only; CV selection (3-fold host-grouped, 12k rows: LR 0.829, SVM 0.818, RF 0.808); calibration.
Test (14,973 URLs, unseen hosts): P 0.940, R 0.893, F1 0.916, false-positive rate 0.065; precision if only 22.5% were bad: 0.799. A random split would have shown F1 0.935.
The style-bias finding: bare domains are 20x more common among bad URLs (2.84% vs 0.14%). Your 2,000 synthetic rows only fixed the 68 listed domains: 98% of 40 unseen legit domains were still flagged Medium+ and 60% High. I added bare-host versions of the dataset's own hosts for both classes; result on 9,290 unseen bare hosts: P 0.816, R 0.721, F1 0.766, false-positive rate 0.213. Still weak, so for bare domains the app shows NO percentage and uses rules (brand impersonation, suspicious TLD, shortener, IP host, '@' trick, punycode).
Even with a path, some legit links get Medium from the model (test: zomato.com/bangalore 44%, paytm.com/pay 26%, github.com/torvalds/linux 18%; irctc, amazon.in, wikipedia were Low).
UPI QR (upi://pay?...) is not a web link: the model is not used. Checks: malformed payee, refund/reward wording, unknown handle, amount. Stored masked.
Not done: domain age/reputation (needs live data), redirect following (we never open links, on purpose).

## 4. Likely viva questions (short honest answers)
1. Why not report accuracy? Fraud is rare (job 4.8%), so "always genuine" already scores 95%.
2. What is calibration? Platt scaling fits a sigmoid to the margin so a score of 0.7 means about 70% of such cases were positive. Without it the sigmoid of an SVM margin is only a ranking score.
3. Why split by host? URLs from the same site look alike; a random split lets the model memorise sites, so the score overstates performance on new sites.
4. Why drop duplicates before splitting? Otherwise the same text is in train and test and the test score is inflated.
5. Why choose the model by cross-validation? Choosing on the test set makes that score optimistic. Here the winners are within noise of the runners-up, so say "similar", not "best".
6. Why no percentage for bare domains? Measured 21% false alarms on unseen hosts; showing a number would mislead.
7. Is the % the real chance of fraud? No. It assumes the training mix (URL: 50/50; job/SMS: the dataset mix). Real-world rates differ.
8. What would improve it? Newer labelled data (Indian SMS and phishing), domain reputation and age, WHOIS, a larger verified allow-list, and a user-feedback loop.
9. Where do rule flags come from? Common scam tactics and Indian advisories; they are our own heuristics and are not validated on data.
10. Linear SVM maths: f(x)=w.x+b, margin 2/||w||, objective 1/2||w||^2 + C*sum(squared hinge) (LinearSVC default); class_weight = n/(k*count).

## 5. SMS failure cases found by manual testing (good material for "Limitations")
| Message type | Model alone said | Truth | Fix |
|---|---|---|---|
| Genuine-format bank debit alert (UPI ref no. + toll-free number) | ~93-96% spam | normal alert format | model skipped for transaction alerts; rules only; page says scammers copy this format |
| "Electricity will be disconnected tonight 9:30 PM... call our officer at +91..." | ~1-2% | widely reported scam (police, DoT and electricity boards have warned about it) | new rule: service cut-off + call/click = High; call-a-personal-mobile rule |
| KYC block + link | 93% | scam | already caught by the block-threat + link rule |
Why the model got #1 wrong: it learned "call + long number + immediately" from 2011 UK premium-number spam, and a 12-digit UPI reference looks like that. Why it got #2 wrong: it never saw Indian utility scams.
Honest limit: a FAKE debit alert and a REAL one can be identical text. The tool can only say "verify in your bank app, never call a number inside the SMS".
Rule changes were made after seeing these examples, so they are tuned to them: do not claim they are validated.
