"""
feature_extractor.py
Extracts numerical features from raw URLs for phishing detection.
"""

import re
import math
import urllib.parse
from datetime import datetime

# ── Suspicious keyword lists ──────────────────────────────────────────────────
PHISHING_KEYWORDS = [
    "login", "signin", "verify", "secure", "account", "update",
    "banking", "paypal", "amazon", "ebay", "apple", "microsoft",
    "password", "confirm", "wallet", "support", "alert",
    "suspended", "unusual", "activity", "limited",
]

TRUSTED_TLDS = {".com", ".org", ".net", ".edu", ".gov"}
SUSPICIOUS_TLDS = {".xyz", ".tk", ".ml", ".ga", ".cf", ".gq", ".pw", ".cc", ".top", ".click"}

# ── Entropy helper ────────────────────────────────────────────────────────────

def _shannon_entropy(text: str) -> float:
    """Returns Shannon entropy of a string (bits per character)."""
    if not text:
        return 0.0
    freq = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in freq.values())


# ── Main extractor ────────────────────────────────────────────────────────────

def extract_features(url: str) -> dict:
    """
    Parse a URL and return a dict of numeric features.

    Parameters
    ----------
    url : str   Raw URL string (with or without scheme)

    Returns
    -------
    dict  Feature name → numeric value
    """
    # Ensure there is a scheme so urllib can parse it
    if not url.startswith(("http://", "https://")):
        url = "http://" + url

    try:
        parsed = urllib.parse.urlparse(url)
    except Exception:
        # Unparseable → return zeroed features
        return {k: 0 for k in _feature_names()}

    netloc  = parsed.netloc or ""
    path    = parsed.path or ""
    query   = parsed.query or ""
    scheme  = parsed.scheme or ""
    full    = url

    # Strip port from netloc for domain analysis
    domain = netloc.split(":")[0] if ":" in netloc else netloc

    # ── URL-level features ────────────────────────────────────────────────────
    url_length          = len(full)
    path_length         = len(path)
    query_length        = len(query)
    num_dots            = full.count(".")
    num_hyphens         = full.count("-")
    num_underscores     = full.count("_")
    num_slashes         = full.count("/")
    num_at_signs        = full.count("@")       # e.g. http://attacker@real.com
    num_question_marks  = full.count("?")
    num_equals          = full.count("=")
    num_ampersands      = full.count("&")
    num_exclamation     = full.count("!")
    num_percent         = full.count("%")       # URL-encoded chars → obfuscation
    url_entropy         = _shannon_entropy(full)

    # Subdomain depth: e.g. a.b.c.com → 2 subdomains
    parts = domain.split(".")
    num_subdomains = max(0, len(parts) - 2) if len(parts) > 2 else 0

    # ── Scheme / HTTPS ────────────────────────────────────────────────────────
    uses_https = 1 if scheme == "https" else 0

    # ── IP address as host ────────────────────────────────────────────────────
    ip_pattern = re.compile(
        r"^(\d{1,3}\.){3}\d{1,3}$"
    )
    has_ip_address = 1 if ip_pattern.match(domain) else 0

    # ── Suspicious & trusted TLD ─────────────────────────────────────────────
    tld = ""
    if "." in domain:
        tld = "." + domain.rsplit(".", 1)[-1].lower()
    has_suspicious_tld = 1 if tld in SUSPICIOUS_TLDS else 0
    has_trusted_tld    = 1 if tld in TRUSTED_TLDS else 0

    # ── Phishing keyword hits ─────────────────────────────────────────────────
    url_lower         = full.lower()
    num_phish_keywords = sum(1 for kw in PHISHING_KEYWORDS if kw in url_lower)
    has_phish_keyword  = 1 if num_phish_keywords > 0 else 0

    # ── Domain-level entropy (high entropy ≈ randomised domain) ──────────────
    domain_entropy = _shannon_entropy(domain)

    # ── Path depth ────────────────────────────────────────────────────────────
    path_depth = len([p for p in path.split("/") if p])

    # ── Digit ratio in domain ────────────────────────────────────────────────
    domain_digits = sum(1 for ch in domain if ch.isdigit())
    digit_ratio   = domain_digits / max(len(domain), 1)

    # ── Hexadecimal obfuscation in path ──────────────────────────────────────
    hex_pattern = re.compile(r"%[0-9a-fA-F]{2}")
    num_hex_obfuscations = len(hex_pattern.findall(path + query))

    # ── Double slash in path (redirect trick) ────────────────────────────────
    has_double_slash_path = 1 if "//" in path else 0

    # ── Long subdomain flag ───────────────────────────────────────────────────
    # Legitimate sites rarely have subdomains > 20 chars
    longest_subdomain_len = max((len(p) for p in parts[:-2]), default=0)
    has_long_subdomain     = 1 if longest_subdomain_len > 20 else 0

    # ── Numeric domain prefix ────────────────────────────────────────────────
    has_numeric_prefix = 1 if (parts and parts[0][0].isdigit()) else 0

    # ── Port in URL ───────────────────────────────────────────────────────────
    has_port = 1 if parsed.port is not None else 0

    return {
        # Lengths
        "url_length":               url_length,
        "path_length":              path_length,
        "query_length":             query_length,
        # Character counts
        "num_dots":                 num_dots,
        "num_hyphens":              num_hyphens,
        "num_underscores":          num_underscores,
        "num_slashes":              num_slashes,
        "num_at_signs":             num_at_signs,
        "num_question_marks":       num_question_marks,
        "num_equals":               num_equals,
        "num_ampersands":           num_ampersands,
        "num_exclamation":          num_exclamation,
        "num_percent":              num_percent,
        "num_hex_obfuscations":     num_hex_obfuscations,
        # Structure
        "num_subdomains":           num_subdomains,
        "path_depth":               path_depth,
        "digit_ratio":              round(digit_ratio, 4),
        # Entropy
        "url_entropy":              round(url_entropy, 4),
        "domain_entropy":           round(domain_entropy, 4),
        # Binary flags
        "uses_https":               uses_https,
        "has_ip_address":           has_ip_address,
        "has_suspicious_tld":       has_suspicious_tld,
        "has_trusted_tld":          has_trusted_tld,
        "has_phish_keyword":        has_phish_keyword,
        "has_double_slash_path":    has_double_slash_path,
        "has_long_subdomain":       has_long_subdomain,
        "has_numeric_prefix":       has_numeric_prefix,
        "has_port":                 has_port,
        # Counts
        "num_phish_keywords":       num_phish_keywords,
    }


def _feature_names() -> list:
    """Return the canonical ordered feature name list."""
    return list(extract_features("http://example.com").keys())


FEATURE_NAMES = _feature_names()


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_urls = [
        "https://www.google.com/search?q=python",
        "http://192.168.1.1/login/verify?user=admin&token=abc123",
        "http://paypal-login-secure.xyz/account/update%20password",
        "https://amazon.com.secure-login.tk/@user?session=xyz",
    ]
    for u in test_urls:
        feats = extract_features(u)
        print(f"\nURL: {u}")
        for k, v in feats.items():
            print(f"  {k:<30} {v}")
