"""
risk_scorer.py
Converts a model's phishing probability into a structured risk report:
  - Numeric risk score (0–100)
  - Risk band  (SAFE / LOW RISK / SUSPICIOUS / PHISHING)
  - Triggered feature flags for human-readable explanation
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from feature_extractor import extract_features, FEATURE_NAMES

# ── Risk band thresholds ──────────────────────────────────────────────────────
# These map phishing probability [0, 1] → risk band label + colour hint

RISK_BANDS = [
    # (upper_bound_exclusive, label, emoji)
    (0.25, "SAFE",       "✅"),
    (0.50, "LOW RISK",   "🟡"),
    (0.75, "SUSPICIOUS", "🟠"),
    (1.01, "PHISHING",   "🚨"),
]

# ── Rule-based red flags used to explain the score ───────────────────────────

FLAG_RULES = [
    ("has_ip_address",        1,   "Host is an IP address, not a domain"),
    ("has_at_signs",          0,   None),   # handled below as num_at_signs
    ("num_at_signs",          1,   "URL contains @ sign (redirect trick)"),
    ("has_suspicious_tld",    1,   "Domain uses a suspicious TLD"),
    ("has_phish_keyword",     1,   "URL contains phishing keywords"),
    ("has_double_slash_path", 1,   "Path contains // (redirect indicator)"),
    ("has_long_subdomain",    1,   "Unusually long subdomain detected"),
    ("has_numeric_prefix",    1,   "Domain starts with digits"),
    ("has_port",              1,   "Non-standard port in URL"),
    ("uses_https",            0,   "No HTTPS — connection is unencrypted"),
    ("num_subdomains",        3,   "More than 2 subdomain levels"),
    ("url_length",            100, "URL is very long (>100 characters)"),
    ("num_hyphens",           4,   "Excessive hyphens in URL"),
    ("digit_ratio",           0.3, "High proportion of digits in domain"),
    ("num_hex_obfuscations",  2,   "URL contains hex-encoded characters"),
    ("num_phish_keywords",    2,   "Multiple phishing keywords detected"),
    ("domain_entropy",        3.5, "Domain name has high randomness (entropy)"),
]

# Features where we flag if value == threshold (equality)
EQUALITY_FLAGS = {"has_ip_address", "num_at_signs", "has_suspicious_tld",
                  "has_phish_keyword", "has_double_slash_path",
                  "has_long_subdomain", "has_numeric_prefix", "has_port"}


def _prob_to_risk_score(prob: float) -> int:
    """Convert probability [0,1] to integer score [0,100]."""
    return min(100, max(0, int(round(prob * 100))))


def _get_risk_band(prob: float) -> tuple[str, str]:
    """Return (label, emoji) for a given probability."""
    for upper, label, emoji in RISK_BANDS:
        if prob < upper:
            return label, emoji
    return "PHISHING", "🚨"


def _extract_red_flags(features: dict) -> list[str]:
    """Apply rule-based checks and return a list of human-readable warnings."""
    flags = []
    for rule_name, threshold, message in FLAG_RULES:
        if message is None:
            continue
        val = features.get(rule_name, 0)

        if rule_name == "uses_https":
            # Flag if NOT https
            if val == 0:
                flags.append(message)
        elif rule_name in EQUALITY_FLAGS:
            # Flag if value >= threshold  (threshold=1 → flag if present)
            if val >= threshold:
                flags.append(message)
        else:
            # Generic: flag if value >= threshold
            if val >= threshold:
                flags.append(message)
    return flags


# ── Public API ────────────────────────────────────────────────────────────────

def score_url(url: str, model, scaler) -> dict:
    """
    Analyse a single URL and return a structured risk report.

    Parameters
    ----------
    url    : raw URL string
    model  : trained sklearn classifier (with predict_proba)
    scaler : fitted StandardScaler

    Returns
    -------
    dict with keys:
        url, features, phish_probability, risk_score,
        risk_band, risk_emoji, red_flags, verdict
    """
    features = extract_features(url)

    # Build feature vector in canonical order
    X = np.array([[features[name] for name in FEATURE_NAMES]], dtype=np.float32)
    X_scaled = scaler.transform(X)

    # Model probability
    prob = float(model.predict_proba(X_scaled)[0, 1])

    risk_score = _prob_to_risk_score(prob)
    band, emoji = _get_risk_band(prob)
    red_flags   = _extract_red_flags(features)

    verdict = (
        "This URL appears legitimate."
        if band == "SAFE"
        else f"This URL is {band.lower()}. Exercise caution."
    )

    return {
        "url":              url,
        "features":         features,
        "phish_probability": round(prob, 4),
        "risk_score":       risk_score,
        "risk_band":        band,
        "risk_emoji":       emoji,
        "red_flags":        red_flags,
        "verdict":          verdict,
    }


def score_batch(urls: list[str], model, scaler) -> list[dict]:
    """Score a list of URLs and return sorted results (highest risk first)."""
    results = [score_url(u, model, scaler) for u in urls]
    return sorted(results, key=lambda r: r["risk_score"], reverse=True)


def print_report(result: dict, verbose: bool = False) -> None:
    """Pretty-print a single score_url result."""
    print("\n" + "─" * 64)
    print(f"  URL        : {result['url']}")
    print(f"  Risk Score : {result['risk_score']}/100  {result['risk_emoji']}  [{result['risk_band']}]")
    print(f"  Probability: {result['phish_probability']:.2%}")
    print(f"  Verdict    : {result['verdict']}")

    if result["red_flags"]:
        print(f"\n  ⚠  Red flags detected:")
        for flag in result["red_flags"]:
            print(f"     • {flag}")
    else:
        print("\n  No red flags detected.")

    if verbose:
        print("\n  Feature values:")
        for k, v in result["features"].items():
            print(f"    {k:<30} {v}")
    print("─" * 64)


if __name__ == "__main__":
    # Demo without a trained model — shows feature extraction and flag logic
    from feature_extractor import extract_features
    test_urls = [
        "https://www.github.com/openai/gpt-4",
        "http://paypal-secure-login.xyz/account/verify%20now",
        "http://192.168.1.1/login?user=admin&pass=1234",
        "https://amazon.com.fake-login.tk/@user?session=abc",
    ]
    for url in test_urls:
        feats = extract_features(url)
        flags = _extract_red_flags(feats)
        print(f"\nURL   : {url}")
        print(f"Flags : {flags if flags else 'none'}")
