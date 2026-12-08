from collections import Counter
from urllib.parse import parse_qs, urlparse
import math
import re
import unicodedata

SUSPICIOUS_KEYWORDS = (
    "login", "verify", "update", "secure", "account",
    "banking", "confirm", "signin", "free", "bonus", "urgent", "wallet"
)

REDIRECT_PARAMS = {"url", "next", "redirect", "redir", "target", "continue", "return", "dest"}

COMMON_TARGETS = ("google", "github", "microsoft", "apple", "amazon", "paypal", "instagram")


def shannon_entropy(text: str) -> float:
    """Compute Shannon entropy in bits per character."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _has_lookalike_brand(hostname: str) -> bool:
    """Flag registrable domain labels that embed a target brand alongside extra tokens."""
    core_host = hostname.split(":")[0]
    labels = core_host.split(".")
    registrable = labels[-2] if len(labels) >= 2 else core_host
    for brand in COMMON_TARGETS:
        if brand in registrable and registrable != brand:
            return True
    return False


def analyze_url(url: str) -> tuple[dict[str, float], list[str]]:
    """Return numeric ML features and human-readable risk reasons for a URL."""
    raw = url.strip()
    normalized = unicodedata.normalize("NFKC", raw)
    if not normalized.startswith(("http://", "https://")):
        normalized = "http://" + normalized

    try:
        parsed = urlparse(normalized)
    except ValueError:
        fallback_features = {
            "url_length": float(len(normalized)),
            "hostname_length": 0.0,
            "path_length": 0.0,
            "query_length": 0.0,
            "dot_count": float(normalized.count(".")),
            "hyphen_count": float(normalized.count("-")),
            "at_symbol_count": float(normalized.count("@")),
            "slash_count": float(normalized.count("/")),
            "digit_count": float(sum(ch.isdigit() for ch in normalized)),
            "has_https": 1.0 if normalized.startswith("https://") else 0.0,
            "has_ip_host": 0.0,
            "non_ascii_host_count": float(sum(1 for ch in raw if ord(ch) > 127)),
            "percent_encoded_count": float(len(re.findall(r"%[0-9a-fA-F]{2}", normalized))),
            "has_redirect_param": 0.0,
            "lookalike_brand_flag": 0.0,
            "host_entropy": 0.0,
            "query_entropy": 0.0,
            "suspicious_keyword_count": float(
                sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in normalized.lower())
            ),
        }
        return fallback_features, ["Malformed URL syntax (invalid host/bracket formatting)"]

    hostname = (parsed.hostname or "").lower()
    path = parsed.path or ""
    query = parsed.query or ""
    full_lower = normalized.lower()

    has_ip_host = 1.0 if re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}", hostname) else 0.0
    non_ascii_count = sum(1 for ch in hostname if ord(ch) > 127)
    encoded_count = len(re.findall(r"%[0-9a-fA-F]{2}", normalized))
    keyword_hits = [kw for kw in SUSPICIOUS_KEYWORDS if kw in full_lower]

    query_keys = {k.lower() for k in parse_qs(query).keys()}
    has_redirect_param = 1.0 if (query_keys & REDIRECT_PARAMS) else 0.0
    lookalike_flag = 1.0 if _has_lookalike_brand(hostname) else 0.0

    host_entropy = shannon_entropy(hostname)
    query_entropy = shannon_entropy(query)

    features = {
        "url_length": float(len(normalized)),
        "hostname_length": float(len(hostname)),
        "path_length": float(len(path)),
        "query_length": float(len(query)),
        "dot_count": float(normalized.count(".")),
        "hyphen_count": float(normalized.count("-")),
        "at_symbol_count": float(normalized.count("@")),
        "slash_count": float(normalized.count("/")),
        "digit_count": float(sum(ch.isdigit() for ch in normalized)),
        "has_https": 1.0 if parsed.scheme == "https" else 0.0,
        "has_ip_host": has_ip_host,
        "non_ascii_host_count": float(non_ascii_count),
        "percent_encoded_count": float(encoded_count),
        "has_redirect_param": has_redirect_param,
        "lookalike_brand_flag": lookalike_flag,
        "host_entropy": float(host_entropy),
        "query_entropy": float(query_entropy),
        "suspicious_keyword_count": float(len(keyword_hits)),
    }

    reasons: list[str] = []
    if has_ip_host:
        reasons.append("Uses a raw IPv4 address instead of a domain name")
    if non_ascii_count > 0:
        reasons.append("Contains non-ASCII / Unicode characters in hostname")
    if lookalike_flag:
        reasons.append("Hostname resembles a known brand with extra deceptive labels")
    if has_redirect_param:
        reasons.append("Includes a redirect/forwarding query parameter")
    if encoded_count >= 2:
        reasons.append(f"Contains {encoded_count} percent-encoded sequences")
    if query_entropy >= 4.0 and len(query) >= 12:
        reasons.append(f"High query string entropy ({query_entropy:.2f} bits/char)")
    if len(keyword_hits) >= 2:
        reasons.append(f"Multiple sensitive/urgency terms: {', '.join(keyword_hits[:4])}")
    if parsed.scheme != "https":
        reasons.append("Does not use HTTPS")

    return features, reasons


def extract_url_features(url: str) -> dict[str, float]:
    """Return numeric features only."""
    features, _ = analyze_url(url)
    return features