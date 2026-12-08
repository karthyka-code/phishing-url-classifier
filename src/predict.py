import argparse
from pathlib import Path
import joblib
import pandas as pd

from src.features import analyze_url

MODEL_PATH = Path("docs/url_classifier_model.joblib")


def score_url(url: str, bundle: dict, threshold: float = 0.5) -> tuple[str, float, list[str]]:
    feats, reasons = analyze_url(url)
    row = pd.DataFrame([feats])[bundle["features"]]
    model = bundle["model"]
    prob = float(model.predict_proba(row)[0][1]) if hasattr(model, "predict_proba") else float(model.predict(row)[0])
    label = "PHISHING / SUSPICIOUS" if prob >= threshold else "LEGITIMATE"
    return label, prob, reasons


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a URL and explain risk signals.")
    parser.add_argument("url", help="Target URL to inspect")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability threshold for flagging a URL (default: 0.5)",
    )
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run 'py -m src.train' first."
        )

    bundle = joblib.load(MODEL_PATH)
    label, prob, reasons = score_url(args.url, bundle, threshold=args.threshold)
    print(f"URL        : {args.url}")
    print(f"Prediction : {label}")
    print(f"Risk Score : {prob:.2f} (threshold: {args.threshold:.2f})")
    if reasons:
        print("Reasons    :")
        for r in reasons:
            print(f"  - {r}")
    else:
        print("Reasons    : No obvious structural/lexical risk flags detected")


if __name__ == "__main__":
    main()