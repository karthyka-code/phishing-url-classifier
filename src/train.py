from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import extract_url_features

MODEL_PATH = Path("docs/url_classifier_model.joblib")

SEED_DATA = [
    ("https://www.google.com/search?q=python", 0),
    ("https://docs.python.org/3/library/urllib.parse.html", 0),
    ("https://github.com/karthyka-code", 0),
    ("https://www.wikipedia.org/wiki/Computer_network", 0),
    ("https://developer.mozilla.org/en-US/docs/Web", 0),
    ("https://www.iitb.ac.in/en/academics", 0),
    ("http://secure-login-verify-account-update.com/auth", 1),
    ("http://192.168.1.45/banking/signin?confirm=1", 1),
    ("http://free-bonus-urgent-login-check.xyz/claim", 1),
    ("http://account-security-update.tk/login/verify", 1),
    ("http://user@paypal-confirm-billing.info/update", 1),
    ("http://verify-your-account-now-free.gq/login", 1),
]


def train_models() -> None:
    df_raw = pd.DataFrame(SEED_DATA, columns=["url", "label"])
    feature_rows = [extract_url_features(u) for u in df_raw["url"]]
    X = pd.DataFrame(feature_rows)
    y = df_raw["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.34, random_state=42, stratify=y
    )

    models = {
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    }

    best_name = ""
    best_model = None
    best_f1 = -1.0

    for name, clf in models.items():
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        print(
            f"{name:18s} | Acc: {acc:.2f} | Prec: {prec:.2f} | "
            f"Rec: {rec:.2f} | F1: {f1:.2f}"
        )
        if f1 >= best_f1:
            best_f1 = f1
            best_name = name
            best_model = clf

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_model, "features": list(X.columns), "name": best_name}, MODEL_PATH)
    print(f"\nSaved best model ({best_name}) to {MODEL_PATH}")


if __name__ == "__main__":
    train_models()