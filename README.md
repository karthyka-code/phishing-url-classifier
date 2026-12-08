# Phishing & Malicious URL Classifier

A Python machine learning and security-analysis project that extracts lexical, structural, Shannon entropy, redirect-parameter, and brand-lookalike features from URLs, compares baseline models (`LogisticRegression` and `RandomForest`), and explains risk indicators from the command line.

## Standout Capabilities
- **Entropy & Obfuscation Signals:** Computes Shannon entropy for hostnames and query strings, plus percent-encoding and redirect-parameter checks.
- **Lookalike & Unicode Checks:** Normalizes hostnames (`NFKC`) and flags non-ASCII characters or deceptive brand-plus-token domain labels.
- **Explainable CLI Output:** Prints probability risk scores alongside human-readable reasons and a configurable `--threshold` flag.

## Project Structure
- `src/features.py` — URL parsing, feature extraction, and human-readable risk reasons
- `src/train.py` — Train/test split, model comparison, and saved model bundle
- `src/predict.py` — CLI URL risk scorer with threshold and risk explanations
- `tests/test_features.py` — Unit tests for feature extraction and risk rules

## Setup (Windows)
```bat
py -m pip install -r requirements.txt