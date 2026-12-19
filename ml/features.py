"""URL-only feature extractor for the Phishing Website Detector.

Design rule (avoid train/serve skew): the backend predicts from a RAW URL
typed by the user, so every feature here must be computable from the URL
string alone -- no page fetch, no DNS lookup, no WHOIS, no external API.

Each function mirrors the definition used when the UCI Phishing Websites
dataset was built, so the values produced at predict time have the same
meaning as the values the model was trained on.

Dropped on purpose: ``SSLfinal_State``. In the UCI data it reflects the
real TLS certificate, and it is the most predictive feature in the
dataset -- but from a URL string alone only the scheme is visible, and
every scheme-based mapping breaks train/serve agreement (measured:
https -> 0 collapses serve-time accuracy to 0.59; https -> 1 makes the
paypal look-alike demo URL score as legitimate). A TLS handshake could
read the real certificate, but that is a live network lookup, not a
URL-string feature. See README.md for the full kept/dropped list.
"""

from __future__ import annotations

import re
from urllib.parse import urlparse

# The exact features the model is trained on, in training order.
# NOTE on SSLfinal_State: it is deliberately NOT in this list. In the UCI
# data it reflects the real TLS certificate (trusted issuer, age >= 1
# year) and is the single most predictive feature (importance 0.72).
# From a URL string alone only the scheme is visible, and every
# scheme-based mapping we tried breaks train/serve agreement:
#   https -> 0, http -> -1 : serve-time test accuracy collapses to 0.59
#     (precision 0.52, recall 0.99 -- the model flags almost everything,
#      and plain-http URLs score as *more* legitimate than https ones)
#   https -> 1, http -> -1 : accuracy 0.83, but the flagship phishing
#     example (paypal look-alike domain) scores as legitimate (0.06)
# A TLS handshake could read the real certificate, but that is a live
# network lookup, not a URL-string feature, so it is out of scope here.
# Dropping the feature costs accuracy (0.91 -> 0.74) but the model is
# honest: train and serve see exactly the same features.
FEATURES = [
    "having_IP_Address",
    "URL_Length",
    "Shortining_Service",
    "having_At_Symbol",
    "double_slash_redirecting",
    "Prefix_Suffix",
    "having_Sub_Domain",
    "port",
    "HTTPS_token",
]

# Human-readable explanations shown when a feature pushes a URL toward
# the "phishing" verdict (i.e. when its value is -1).
RISK_EXPLANATIONS = {
    "having_IP_Address": "Uses an IP address instead of a domain name",
    "URL_Length": "Unusually long URL, a common way to hide the real destination",
    "Shortining_Service": "Uses a URL-shortening service that hides the real address",
    "having_At_Symbol": "Contains an '@' symbol, which can hide the real destination",
    "double_slash_redirecting": "Contains '//' after the domain, a redirection trick",
    "Prefix_Suffix": "Domain contains a hyphen, often used to imitate real brands",
    "having_Sub_Domain": "Too many subdomains for a normal website address",
    "port": "Uses a non-standard port",
    "HTTPS_token": "Contains the word 'https' inside the domain name, a mimicry trick",
}

_IPV4_RE = re.compile(
    r"(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}"
    r"(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)"
)
_IPV6_RE = re.compile(r"^(?:[0-9a-fA-F]{0,4}:){2,7}[0-9a-fA-F]{0,4}$")

# Common URL shorteners (UCI rule: host is a known shortening service).
SHORTENERS = {
    "bit.ly", "goo.gl", "tinyurl.com", "ow.ly", "t.co", "bit.do", "mcaf.ee",
    "su.pr", "is.gd", "cli.gs", "bc.vc", "twitthis.com", "u.to", "j.mp",
    "buzurl.com", "cutt.us", "u.bb", "yourls.org", "x.co", "prettylinkpro.com",
    "scrnch.me", "filoops.info", "vzturl.com", "qr.net", "1url.com",
    "tweez.me", "v.gd", "tr.im", "link.zip.net", "shorturl.at", "rb.gy",
    "tiny.cc", "s.id", "bl.ink", "short.io", "rebrand.ly", "cutt.ly",
}


def normalize_url(raw: str) -> str:
    """Trim whitespace and assume https:// when no scheme is given."""
    url = (raw or "").strip()
    if not url:
        raise ValueError("URL is empty")
    if "://" not in url:
        url = "https://" + url
    return url


def _hostname(url: str) -> str:
    try:
        host = urlparse(url).hostname or ""
    except ValueError:
        host = ""
    return host.lower()


def extract_features(raw_url: str) -> dict:
    """Compute the 10 URL-only features for a raw URL.

    Values follow the UCI coding:  1 = looks legitimate,
    0 = suspicious,  -1 = looks like phishing.
    """
    url = normalize_url(raw_url)
    host = _hostname(url)
    try:
        port = urlparse(url).port
    except ValueError:
        port = -1  # out-of-range port -> treat as non-standard

    # 1. having_IP_Address: host is an IPv4 or IPv6 address, not a name.
    has_ip = bool(_IPV4_RE.search(host) or _IPV6_RE.match(host))
    f_ip = -1 if has_ip else 1

    # 2. URL_Length: < 54 legitimate, 54-75 suspicious, > 75 phishing.
    n = len(url)
    f_len = 1 if n < 54 else (0 if n <= 75 else -1)

    # 3. Shortining_Service: host is (or is under) a known shortener.
    short = any(host == s or host.endswith("." + s) for s in SHORTENERS)
    f_short = -1 if short else 1

    # 4. having_At_Symbol: '@' anywhere in the URL.
    f_at = -1 if "@" in url else 1

    # 5. double_slash_redirecting: a '//' appearing after position 7
    # (i.e. beyond the "https://" scheme prefix).
    f_slash = -1 if url.rfind("//") > 7 else 1

    # 6. Prefix_Suffix: a '-' in the domain name.
    f_dash = -1 if "-" in host else 1

    # 7. having_Sub_Domain: dots in the host -- 1 legitimate,
    # 2 suspicious, more than 2 phishing (UCI rule, www. included).
    dots = host.count(".")
    f_sub = 1 if dots == 1 else (0 if dots == 2 else -1)

    # 8. port: no explicit port, or a standard one (80/443), is fine.
    f_port = 1 if port in (None, 80, 443) else -1

    # 9. HTTPS_token: the word 'https' inside the domain itself.
    f_token = -1 if "https" in host else 1

    return {
        "having_IP_Address": f_ip,
        "URL_Length": f_len,
        "Shortining_Service": f_short,
        "having_At_Symbol": f_at,
        "double_slash_redirecting": f_slash,
        "Prefix_Suffix": f_dash,
        "having_Sub_Domain": f_sub,
        "port": f_port,
        "HTTPS_token": f_token,
    }


def extract_feature_vector(raw_url: str) -> list:
    """Feature values in the exact order the model was trained on."""
    feats = extract_features(raw_url)
    return [feats[name] for name in FEATURES]


def risk_factors(raw_url: str) -> list:
    """Human-readable reasons a URL looks like phishing (features == -1)."""
    feats = extract_features(raw_url)
    return [RISK_EXPLANATIONS[name] for name in FEATURES if feats[name] == -1]
