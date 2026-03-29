"""
dataset_builder.py
Generates a synthetic labelled dataset of legitimate (0) and phishing (1) URLs,
then extracts features and saves as CSV.

In a production setting you would swap this module out for a real dataset such as:
  - PhishTank (https://www.phishtank.com/developer_info.php)
  - ISCX URL Dataset
  - OpenPhish feed
"""

import random
import string
import csv
import os
import sys

# Allow running from any working directory
sys.path.insert(0, os.path.dirname(__file__))
from feature_extractor import extract_features, FEATURE_NAMES

# ── Seed for reproducibility ──────────────────────────────────────────────────
random.seed(42)

# ── Building blocks ───────────────────────────────────────────────────────────
LEGIT_DOMAINS = [
    "google.com", "youtube.com", "facebook.com", "twitter.com",
    "wikipedia.org", "amazon.com", "reddit.com", "linkedin.com",
    "github.com", "stackoverflow.com", "microsoft.com", "apple.com",
    "netflix.com", "spotify.com", "dropbox.com", "slack.com",
    "shopify.com", "stripe.com", "twitch.tv", "discord.com",
]

LEGIT_SUBDOMAINS = ["www", "mail", "docs", "support", "blog", "news", "api", ""]

LEGIT_PATHS = [
    "/", "/about", "/contact", "/products", "/services",
    "/blog/post-1", "/docs/getting-started", "/search?q=python",
    "/user/profile", "/settings", "/faq", "/pricing",
]

SUSPICIOUS_TLDS = [".xyz", ".tk", ".ml", ".ga", ".cf", ".gq", ".pw", ".cc", ".top", ".click"]
PHISH_KEYWORDS  = ["login", "secure", "verify", "account", "update", "banking", "paypal",
                   "amazon", "apple", "signin", "confirm", "password", "support", "alert"]
LEGIT_BRANDS    = ["paypal", "amazon", "apple", "microsoft", "netflix", "google", "ebay"]


def _rand_str(length: int, chars: str = string.ascii_lowercase) -> str:
    return "".join(random.choices(chars, k=length))


def _rand_domain(length_range=(4, 12)) -> str:
    length = random.randint(*length_range)
    return _rand_str(length)


def _rand_ip() -> str:
    return ".".join(str(random.randint(0, 255)) for _ in range(4))


# ── Legitimate URL generators ─────────────────────────────────────────────────

def _gen_legit_url() -> str:
    domain    = random.choice(LEGIT_DOMAINS)
    subdomain = random.choice(LEGIT_SUBDOMAINS)
    path      = random.choice(LEGIT_PATHS)
    scheme    = "https"
    if subdomain:
        return f"{scheme}://{subdomain}.{domain}{path}"
    return f"{scheme}://{domain}{path}"


# ── Phishing URL generators ───────────────────────────────────────────────────

def _gen_phish_brand_spoof() -> str:
    """e.g. paypal-secure-login.xyz/account/verify"""
    brand = random.choice(LEGIT_BRANDS)
    kw    = random.choice(PHISH_KEYWORDS)
    tld   = random.choice(SUSPICIOUS_TLDS)
    path  = f"/{kw}/{_rand_str(6)}"
    return f"http://{brand}-{kw}{tld}{path}"


def _gen_phish_subdomain_spoof() -> str:
    """e.g. paypal.com.attacker.xyz/login"""
    brand  = random.choice(LEGIT_BRANDS)
    attack = _rand_domain()
    tld    = random.choice(SUSPICIOUS_TLDS)
    kw     = random.choice(PHISH_KEYWORDS)
    return f"http://{brand}.com.{attack}{tld}/{kw}"


def _gen_phish_ip_url() -> str:
    """e.g. http://192.168.0.1/login/verify?user=admin"""
    ip   = _rand_ip()
    kw   = random.choice(PHISH_KEYWORDS)
    path = f"/{kw}/verify"
    qs   = f"?user=admin&token={_rand_str(16, string.hexdigits)}"
    return f"http://{ip}{path}{qs}"


def _gen_phish_long_url() -> str:
    """Very long URL with obfuscation and keywords."""
    brand  = random.choice(LEGIT_BRANDS)
    kw     = random.choice(PHISH_KEYWORDS)
    noise  = _rand_str(30)
    tld    = random.choice(SUSPICIOUS_TLDS)
    encoded = "%20%61%64%6D%69%6E"
    return f"http://secure-{brand}-{kw}-{noise}{tld}/{kw}/confirm/{encoded}?id={_rand_str(20)}"


def _gen_phish_at_redirect() -> str:
    """http://attacker@paypal.com style"""
    brand   = random.choice(LEGIT_BRANDS)
    attacker = _rand_domain()
    tld     = random.choice(SUSPICIOUS_TLDS)
    return f"http://{attacker}{tld}@{brand}.com/login"


def _gen_phish_numeric_prefix() -> str:
    """e.g. 192update-paypal.com"""
    brand = random.choice(LEGIT_BRANDS)
    num   = random.randint(100, 999)
    kw    = random.choice(PHISH_KEYWORDS)
    tld   = random.choice(SUSPICIOUS_TLDS)
    return f"http://{num}{kw}-{brand}{tld}/{kw}"


PHISH_GENERATORS = [
    _gen_phish_brand_spoof,
    _gen_phish_subdomain_spoof,
    _gen_phish_ip_url,
    _gen_phish_long_url,
    _gen_phish_at_redirect,
    _gen_phish_numeric_prefix,
]


# ── Dataset assembly ──────────────────────────────────────────────────────────

def build_dataset(
    n_legit: int = 2000,
    n_phish: int = 2000,
    output_path: str = "phishing_dataset.csv",
) -> str:
    """
    Build a balanced CSV dataset with features + label column.

    Parameters
    ----------
    n_legit      : number of legitimate URL samples
    n_phish      : number of phishing URL samples
    output_path  : path to write the CSV file

    Returns
    -------
    str  path to the written CSV
    """
    rows = []

    print(f"Generating {n_legit} legitimate URLs...")
    for _ in range(n_legit):
        url  = _gen_legit_url()
        feats = extract_features(url)
        feats["url"]   = url
        feats["label"] = 0          # 0 = legitimate
        rows.append(feats)

    print(f"Generating {n_phish} phishing URLs...")
    for _ in range(n_phish):
        gen  = random.choice(PHISH_GENERATORS)
        url  = gen()
        feats = extract_features(url)
        feats["url"]   = url
        feats["label"] = 1          # 1 = phishing
        rows.append(feats)

    # Shuffle
    random.shuffle(rows)

    # Write CSV
    fieldnames = ["url"] + FEATURE_NAMES + ["label"]
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Dataset saved → {output_path}  ({len(rows)} rows)")
    return output_path


if __name__ == "__main__":
    build_dataset(
        n_legit=2000,
        n_phish=2000,
        output_path="phishing_dataset.csv",
    )
