# PhishRisk

**A machine-learning URL phishing detector that tells you *how risky a link is* and *why*, before you ever open the page.**

College project, Sree Chitra Thirunal College of Engineering, Department of Computer Science (course PBCMT304, Concepts in Machine Learning).

![PhishRisk demo](images/demo.gif)

> Paste a link, press SCAN, and get a verdict, a risk level, the signals that were noticed, and a phishing probability.

---

## Why this project

Phishing links are the most common way passwords and card details get stolen. People cannot reliably judge a URL by eye, and the padlock / `https` no longer helps: many phishing sites use `https` too. Blacklists miss links that were registered an hour ago.

PhishRisk judges a link from its **text** (and a few public facts about the domain), so it is fast, needs no page download by default, and works on links it has never seen.

It was also built with one rule in mind: **high accuracy on a dataset is not proof it works on real websites.** The first model scored 99.5% on its test set yet got only about 1 in 3 real websites right. The project is the story of finding out why and fixing it, nine rounds in total (see [How it was validated](#how-it-was-validated)).

---

## Examples

These are real results from the running app.

| URL entered | Verdict | Score | Why |
|---|---|---|---|
| `paypal.com` | LEGITIMATE | 3.06% | Well-known domain (Tranco rank 170), nothing suspicious in the text |
| `paypa1.com` (digit **1**, not letter **l**) | PHISHING | 95.0% | Typosquat rule: imitates "paypal" |
| `https://wikipedia.org` | LEGITIMATE | 12.35% | Tranco rank 31 |
| `GitHub.com//login` | LEGITIMATE | 0.46% | Tranco rank 29, even with an odd double slash |
| `paypal-login-verify.azurewebsites.net/login` | PHISHING | 86.58% | Words like login/verify, and hosted on a shared platform, so the platform's good name is **not** trusted |
| `neverssl.com` (plain http) | Check manually | 27.6% | No reputation evidence; the app says "not sure" rather than guess |

![Results from the app](images/app_results.png)

The genuine PayPal site (letter `l`) and the fake `paypa1.com` (digit `1`) are different domains and get opposite verdicts, as they should:

![paypal.com result](images/result_paypal_real.png)

### How the score is shown

| Final score | Level | What the app says |
|---|---|---|
| below 25% | Low risk | LEGITIMATE |
| 25% to below 50% | Suspicious | LEGITIMATE, but "check manually" |
| 50% or more | High risk | PHISHING |

![Risk bands](images/risk_bands.png)

---

## How it works

Every URL goes through the same steps:

1. **Normalise**: add `https://` if the scheme is missing.
2. **Rules first**: a look-alike character (homograph / punycode) or a near-miss of a famous brand name (typosquat, like `paypa1`) is flagged immediately at 95%.
3. **Features**: 17 numbers are computed from the URL text only (see below).
4. **Random Forest**: 300 trees vote; the share voting "phishing" is the raw score.
5. **Calibration**: Platt scaling turns the raw score into a more trustworthy probability.
6. **Reputation**: a top-100,000 site (Tranco rank) lowers the score; a brand-new domain (RDAP age under 30 / 180 days) raises it; shared hosting platforms get no free trust.
7. **Optional page scan**: if ticked, the page HTML (never scripts) is read for password forms and warning signs. It can only *raise* a score.
8. **Verdict** with the reasons.

![Request flow](images/request_flow.png)

### Architecture

![Architecture](images/architecture.png)

### The 17 features

All are computed with simple string operations, so extraction takes microseconds and is safe on hostile input.

| Group | Features |
|---|---|
| Size | `url_length`, `hostname_length`, `path_length` |
| Structure | `num_subdomains`, `num_dots`, `tld_length`, `num_query_params` |
| Characters | `num_digits`, `num_special_chars` (`- _ @ %`), `has_at_symbol`, `entropy` |
| Signals | `uses_https`, `has_ip`, `keyword_count` (login, verify, secure, account, update, signin, bank), `is_shortened` |
| Character set | `has_non_ascii`, `is_punycode_needed` |

**Worked example** (from the project report):

| Feature | `https://en.wikipedia.org/wiki/Artificial_intelligence` | `http://sbi-kyc-update-online.com/verify?acc=88213` |
|---|---|---|
| url_length | 53 | 49 |
| num_digits | 0 | 5 |
| keyword_count | 0 | 2 |
| uses_https | 1 | 0 |
| entropy | 4.10 | 4.72 |

---

## How it was validated

After every retraining the model was tested on **real URLs that were not in the dataset**. Each failure was traced to a root cause (for example, `path_length` carried 43% of the decision because every legitimate URL in the first dataset had no path) and repaired with better data or an explicit rule.

![Nine rounds](images/dataset_rounds.png)
![Validation loop](images/validation_loop.png)

**Honest comparison.** On the first dataset every model looks excellent. On the rebuilt, shortcut-free dataset the real difficulty shows, and Random Forest still leads:

![Model comparison](images/model_comparison.png)

**Real-world check.** On the hand-built and click-through test URLs, every phishing URL scored 0.87 or more and every genuine one scored below 0.48:

![Real-world scores](images/real_world_scores.png)

**Calibration.** Platt scaling improved Brier score from 0.0708 to 0.0666 and expected calibration error from 0.0495 to 0.0350:

![Calibration](images/calibration.png)

| Result | Value |
|---|---|
| Final model test accuracy | about 93% |
| Fresh-data accuracy (never used in training) | 91.6% (precision 0.869, recall 0.715) |
| Real-world URLs judged correctly (84 tested) | 84 of 84 |
| First model: real websites judged correctly | about 33% (despite 99.5% test accuracy) |

---

## Project files

| File | What it does |
|---|---|
| `app.py` | Flask app: URL normalisation, combines every step, served by Waitress on port 5001 |
| `features.py` | The 17-feature extractor (shared by training and the app) |
| `rules.py` | Homograph and typosquat checks |
| `calibrate.py`, `calibration.json` | Platt calibration curve and how it is applied |
| `reputation.py` | Tranco rank, domain age (RDAP), shared-hosting list, score adjustment |
| `content_check.py` | Optional page scan (HTML only, scripts never run) |
| `build_tranco.py` | Builds the Tranco top-100k file used for the rank lookup |
| `templates/` | The web interface |
| `calibration_cell_fresh_data.py`, `colab_eda_cell.py`, `colab_model_plots_cell.py` | Google Colab cells for calibration, data exploration and plots |

## Run it on your computer

1. Install Python 3 and the packages:

        pip install flask waitress scikit-learn joblib numpy pandas

2. Start the app:

        python app.py

3. Open http://127.0.0.1:5001 in your browser, paste a URL and press **SCAN**.

Use the same scikit-learn version that was used for training, or the saved model may not load.

## Known limitations

- A phishing form placed on a trusted platform (for example a Google Sites page) is judged by its address, so it can pass.
- Plain-`http` sites with no reputation evidence land in "check manually".
- The typosquat rule knows 20 brands; the homograph rule flags any non-ASCII hostname.
- The shortener check matches by substring, so hosts ending in `t.com` (like `flipkart.com`) can be wrongly treated as the `t.co` shortener.
- Small dataset (thousands of URLs); runs locally only.

## Tools

Python, scikit-learn, Flask, Waitress, pandas, NumPy, joblib, Google Colab, the Tranco ranking, the OpenPhish feed, and the RDAP domain registry service.

## Team

Asin Aiwa Bijoy, Gopika B S, Shweta Narayanan, Svastika A N. Guide: Mrs. Remeya N, Assistant Professor, Department of Computer Science.


It runs as a Flask + Waitress web app on the local machine and returns a verdict,
a risk level and the reasons behind it.

## Files
- `app.py`, `features.py`, `rules.py`, `calibrate.py`: the web app and detection logic
- `reputation.py`: Tranco rank, domain age and score adjustment
- `content_check.py`: optional page scan (HTML only, scripts never run)
- `build_tranco.py`: builds the Tranco top-100k file used for rank lookup
- `calibration_cell_fresh_data.py`, `colab_eda_cell.py`, `colab_model_plots_cell.py`: Google Colab cells for calibration, EDA and plots
- `templates/`: HTML interface

## Run
    pip install flask waitress scikit-learn joblib numpy pandas
    python app.py

Then open http://127.0.0.1:5001
