from src.features import analyze_url, extract_url_features


def test_ip_host_and_keywords_detected():
    feats, reasons = analyze_url("http://192.168.0.10/login/verify-account")
    assert feats["has_ip_host"] == 1.0
    assert feats["has_https"] == 0.0
    assert feats["suspicious_keyword_count"] >= 2.0
    assert any("IPv4" in r for r in reasons)


def test_lookalike_brand_and_redirect_param():
    feats, reasons = analyze_url("https://example.com/auth?redirect=https://evil.test&next=1")
    assert feats["has_redirect_param"] == 1.0
    assert any("redirect" in r.lower() for r in reasons)

    lookalike_feats, lookalike_reasons = analyze_url("http://paypal-security-check.com/login")
    assert lookalike_feats["lookalike_brand_flag"] == 1.0
    assert any("brand" in r.lower() for r in lookalike_reasons)


def test_https_domain_features():
    feats = extract_url_features("https://docs.python.org/3/")
    assert feats["has_https"] == 1.0
    assert feats["has_ip_host"] == 0.0
    assert feats["url_length"] > 15.0
