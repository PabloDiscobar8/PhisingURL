# URL Phishing Detection Tool

A machine-learning based URL analyser that classifies URLs as legitimate or
phishing using feature engineering and a Random Forest classifier.

## Project Structure

```
phishing_detector/
├── feature_extractor.py   # Extracts 29 features from any URL
├── dataset_builder.py     # Generates synthetic labelled training data
├── preprocessor.py        # Scales features and splits into train/test
├── model_trainer.py       # Trains Random Forest + evaluation report
├── risk_scorer.py         # Converts probability → risk band + red flags
├── detector.py            # Main CLI entry point
└── requirements.txt
```

## Features Extracted (29 total)

| Category        | Features |
|----------------|----------|
| Length          | url_length, path_length, query_length |
| Character counts| num_dots, num_hyphens, num_underscores, num_slashes, num_at_signs, num_question_marks, num_equals, num_ampersands, num_exclamation, num_percent, num_hex_obfuscations |
| Structure       | num_subdomains, path_depth, digit_ratio |
| Entropy         | url_entropy, domain_entropy |
| Binary flags    | uses_https, has_ip_address, has_suspicious_tld, has_trusted_tld, has_phish_keyword, has_double_slash_path, has_long_subdomain, has_numeric_prefix, has_port |
| Keyword count   | num_phish_keywords |

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model (generates dataset + trains + saves model)
python detector.py --train

# 3. Analyse a URL
python detector.py --url "http://paypal-secure-login.xyz/account/verify"

# 4. Analyse a file of URLs
python detector.py --file urls.txt

# 5. Interactive mode
python detector.py --interactive

# 6. Verbose output (see all 29 feature values)
python detector.py --url "https://google.com" --verbose
```

## Risk Bands

| Score   | Band        | Meaning |
|---------|-------------|---------|
| 0–24    | ✅ SAFE       | Very likely legitimate |
| 25–49   | 🟡 LOW RISK   | Probably fine, minor concerns |
| 50–74   | 🟠 SUSPICIOUS | Exercise caution |
| 75–100  | 🚨 PHISHING   | Do not visit |

## Example Output

```
────────────────────────────────────────────────────────────────
  URL        : http://paypal-secure-login.xyz/account/verify
  Risk Score : 94/100  🚨  [PHISHING]
  Probability: 94.12%
  Verdict    : This URL is phishing. Exercise caution.

  ⚠  Red flags detected:
     • Domain uses a suspicious TLD
     • URL contains phishing keywords
     • Multiple phishing keywords detected
────────────────────────────────────────────────────────────────
```

## Using a Real Dataset

To replace the synthetic data with a real phishing dataset:

1. Download from [PhishTank](https://www.phishtank.com/developer_info.php)
   or [ISCX URL Dataset](https://www.unb.ca/cic/datasets/url-2016.html)

2. Convert to CSV with columns:  `url`, `label` (0=legit, 1=phish)

3. Run feature extraction:
```python
from feature_extractor import extract_features
import csv

rows = []
with open("raw_dataset.csv") as f:
    for row in csv.DictReader(f):
        feats = extract_features(row["url"])
        feats["url"]   = row["url"]
        feats["label"] = row["label"]
        rows.append(feats)

# Save to phishing_dataset.csv and run python detector.py --train
```

## Model Performance (on synthetic data)

Typical results on 4000-sample balanced dataset:

- Accuracy: ~97%
- ROC-AUC: ~0.99
- F1 (Phishing): ~0.97

Real-world datasets will give lower but more meaningful numbers.
