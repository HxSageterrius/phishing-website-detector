# Phishing Website Detector

A full-stack ML course project: paste a URL, get a verdict — **phishing** or
**legitimate** — with a confidence score, a 0–100 risk score, and the exact
reasons the URL looks suspicious.

Built for a BSCS course project (Lahore Garrison University). Runs entirely
on CPU, locally, with no external services: the model judges a site from
its **address alone** — it never fetches the page, never does a DNS or
WHOIS lookup, and never calls any API.

## Architecture

```
User types a URL
      │
      ▼
┌─────────────┐   POST /predict {"url": ...}   ┌──────────────────┐
│  Frontend   │ ─────────────────────────────► │  Backend (FastAPI│
│  React +    │ ◄───────────────────────────── │  :8000)          │
│  Vite + TS  │   {"verdict", "confidence",    │  loads model.joblib│
│  + Tailwind │    "risk_score",               │  extracts 9 URL  │
│  :5173      │    "risk_factors"}             │  features, predicts│
└─────────────┘                                └──────┬───────────┘
                                                      │ joblib
                                                      ▼
                                               ┌──────────────────┐
                                               │  Random Forest   │
                                               │  (200 trees)     │
                                               │  trained by      │
                                               │  ml/train.py     │
                                               └──────────────────┘
```

## Quick start

```bash
# 1. Python environment (Python 3.12)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Train (dataset already in ml/; re-run any time)
python ml/train.py

# 3. Backend (terminal 1)
uvicorn backend.app:app --host 127.0.0.1 --port 8000

# 4. Frontend (terminal 2)
cd frontend
npm install
npm run dev        # http://localhost:5173
# or: npm run build && npm run preview
```

Open http://localhost:5173, paste a URL, click **Check URL**.

## API

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | `{"status": "ok", "model": "RandomForest", "features": 9}` |
| `/predict` | POST | Body `{"url": "..."}`. Returns `verdict` (`phishing` / `legitimate`), `confidence` (0–1), `risk_score` (0–100), `risk_factors` (human-readable reasons), `model`, `features_used`. Missing scheme is assumed to be `https://`. Empty or non-URL input returns 400. |

## Dataset

**UCI Phishing Websites** — https://archive.ics.uci.edu/dataset/327/phishing+websites
(local copy: `ml/Training Dataset.arff`, also in `ml/phishing.zip`)

- 11,055 websites: 4,898 phishing (44.3%), 6,157 legitimate
- 30 features + label, collected 2015 (PhishTank + Yahoo directory)
- Split: 80/20 stratified, `random_state=42` (8,844 train / 2,211 test)

## The model

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Random Forest (shipped)** | **74.2%** | **68.4%** | **77.6%** | **72.7%** |
| Logistic Regression (baseline) | 71.0% | 68.2% | 64.8% | 66.5% |
| Random Forest, all 30 features (reference only, NOT shipped) | 97.7% | 98.0% | 96.7% | 97.4% |

The 30-feature number is the honest cost of the design rule: page-content,
WHOIS and reputation features are worth ~23 points of accuracy, and this
project deliberately does not use them.

## Features: 9 kept, 21 dropped

The backend must predict from a **raw URL typed by the user**, so the model
is trained ONLY on features the predict-time extractor can compute from
the URL string alone. Anything needing a page fetch, DNS, WHOIS, a TLS
handshake or an external service is out — otherwise training and serving
would disagree (train/serve skew).

**Kept (9)** — see `ml/features.py` for the exact rules:

| Feature | Rule |
|---|---|
| having_IP_Address | Host is an IPv4/IPv6 address, not a name |
| URL_Length | < 54 legitimate, 54–75 suspicious, > 75 phishing |
| Shortining_Service | Host is a known URL shortener (bit.ly, tinyurl, …) |
| having_At_Symbol | `@` anywhere in the URL |
| double_slash_redirecting | `//` appearing after position 7 |
| Prefix_Suffix | `-` in the domain name |
| having_Sub_Domain | Dots in the host: 1 legitimate, 2 suspicious, > 2 phishing |
| port | Explicit port other than 80/443 |
| HTTPS_token | The word `https` inside the domain itself |

**Dropped (21)** — and why:

| Feature(s) | Why it cannot be computed from the URL string |
|---|---|
| Favicon, Request_URL, URL_of_Anchor, Links_in_tags, SFH, on_mouseover, RightClick, popUpWidnow, Iframe | Need the page's HTML/JS — a live fetch |
| Submitting_to_email | Needs the page's form target |
| Redirect | Needs following HTTP redirects |
| Abnormal_URL | Needs page content; from a raw URL the host is always present, so it would be a constant |
| Domain_registeration_length, age_of_domain, DNSRecord | Need WHOIS / DNS lookups |
| web_traffic, Page_Rank, Google_Index, Links_pointing_to_page, Statistical_report | Need external reputation services (Alexa, PageRank, Google index, PhishTank) |
| **SSLfinal_State** | Needs the real TLS certificate. See below — this one was measured, not guessed. |

### The SSLfinal_State story (good viva material)

In the UCI data, `SSLfinal_State` reflects the real certificate (trusted
issuer, age ≥ 1 year) and is the single most predictive feature
(importance 0.72: SSL=1 is 11% phishing, SSL=0 is 98% phishing). From a
URL string only the scheme is visible, so we tried both mappings and
measured what happens when training and serving disagree:

- `https → 0, http → -1`: serve-time test accuracy collapses to **59%**
  (precision 0.52, recall 0.99 — it flags almost everything, and plain
  HTTP URLs score as *more* legitimate than HTTPS ones).
- `https → 1, http → -1`: accuracy 83%, but the flagship phishing demo
  (a PayPal look-alike domain) scores as legitimate (0.06).

A TLS handshake could read the real certificate, but that is a live
network lookup, not a URL-string feature. So the feature was **dropped**.
Dropping it costs accuracy (91% → 74% on the true-label test set), but
train and serve now see exactly the same features — no skew.

## Honest limitations

- **URL-only judgement.** The model never sees page content, certificates
  or domain age. A well-made phishing page on a clean-looking URL will
  pass. The 30-feature reference (97.7%) shows what those signals add.
- **A bare IP address alone does not flag a site.** In this 2015 dataset
  about half of IP-address URLs are legitimate (university and small
  servers hosted on bare IPs) — an exact-pattern check found 12 training
  rows matching "IP address + otherwise clean URL", 0 of them phishing.
  The model needs corroborating signals (length, hyphens, subdomains).
- **Old data.** The dataset is from 2015: many legitimate sites were
  still plain HTTP then, and modern phishing (homograph domains, abused
  legitimate services, HTTPS phishing) is under-represented.
- **Shortened URLs are weak evidence.** A shortener alone is not enough
  for this model to call a link phishing.
- **Not a security product.** ~32% of flagged URLs are false positives
  (precision 68.4%). It is a course project and a triage aid, not a
  replacement for a browser's safe-browsing list.

## Example URLs (verified against the live model)

Legitimate — `https://www.google.com`, `https://www.github.com`
(risk 0/100).

Phishing — long, hyphenated, multi-subdomain look-alikes (risk 64/100):

- `https://www.paypal.com.secure-login-verify.tk/signin?sessionid=abc123456&user=verify-your-account-now`
- `https://login.microsoftonline.com.verify-account.ru/reset-password?token=abc123&redirect=update-now`

## Files

```
ml-phishing-detector/
├── README.md
├── requirements.txt          # backend Python deps
├── .venv/                    # local virtualenv (created by you, not committed)
├── ml/
│   ├── Training Dataset.arff # UCI dataset (11,055 rows)
│   ├── phishing.zip          # original UCI download
│   ├── features.py           # URL-only feature extractor (the 9 features)
│   ├── train.py              # training + evaluation + 30-feature reference
│   ├── model.joblib          # trained RandomForest (generated)
│   ├── metrics.json          # test metrics (generated)
│   └── features.json         # feature list in training order (generated)
├── backend/
│   └── app.py                # FastAPI: GET /health, POST /predict
└── frontend/
    ├── src/App.tsx           # single-page app (calls the real API)
    ├── src/metrics.json      # copy of ml/metrics.json for the stats strip
    └── ...                   # Vite + React + TypeScript + Tailwind
```

## For the viva

- **Why only 9 features?** Train/serve skew: the model may only use what
  the extractor can compute from a raw URL. Everything else was dropped
  and the cost was measured (97.7% → 74.2%).
- **Why Random Forest over Logistic Regression?** Higher F1 on the same
  test set (0.727 vs 0.665), and it handles the -1/0/1 ordinal features
  without scaling.
- **Why is precision only 68%?** URL-only signals overlap heavily with
  legitimate URLs (shorteners, subdomains, long links all occur on real
  sites). Recall (77.6%) is the more important number for a security
  triage tool — missing a phishing site is worse than a false alarm.
- **What would improve it?** Fetching the page (content features),
  checking the TLS certificate, and domain-age/WHOIS lookups — exactly
  the 21 dropped features — plus fresher data than 2015.
