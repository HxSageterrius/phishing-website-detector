"""Train the phishing detector on the UCI Phishing Websites dataset.

Only the 9 URL-computable features (see features.py) are used -- every
other UCI column is dropped because it needs a live page fetch, a DNS /
WHOIS lookup, a TLS handshake, or an external reputation service, none
of which the predict-time extractor can do. Metrics reported here are
therefore the honest accuracy of the URL-only model, not of the full
30-feature dataset (a 30-feature reference run is printed for
comparison, but it is NOT shipped).

Outputs (in this directory):
  model.joblib   -- the best model (RandomForest unless Logistic Regression
                    somehow beats it) + the feature list, for the backend
  metrics.json   -- test-set metrics for both models + dataset info
  features.json  -- the exact feature list, in training order

Run:  python ml/train.py   (from the project root, venv active)
Dataset: ml/Training Dataset.arff  (UCI, archive.ics.uci.edu, dataset 327)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEATURES  # noqa: E402

ROOT = Path(__file__).resolve().parent
ARFF_PATH = ROOT / "Training Dataset.arff"
MODEL_PATH = ROOT / "model.joblib"
METRICS_PATH = ROOT / "metrics.json"
FEATURES_PATH = ROOT / "features.json"

# All 30 UCI columns, in file order (Result is the label, last column).
ALL_COLUMNS = [
    "having_IP_Address", "URL_Length", "Shortining_Service",
    "having_At_Symbol", "double_slash_redirecting", "Prefix_Suffix",
    "having_Sub_Domain", "SSLfinal_State", "Domain_registeration_length",
    "Favicon", "port", "HTTPS_token", "Request_URL", "URL_of_Anchor",
    "Links_in_tags", "SFH", "Submitting_to_email", "Abnormal_URL",
    "Redirect", "on_mouseover", "RightClick", "popUpWidnow", "Iframe",
    "age_of_domain", "DNSRecord", "web_traffic", "Page_Rank",
    "Google_Index", "Links_pointing_to_page", "Statistical_report",
    "Result",
]


def load_arff(path: Path):
    """Minimal ARFF reader: returns (X, y) as int numpy arrays."""
    rows = []
    in_data = False
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            if line.lower().startswith("@data"):
                in_data = True
                continue
            if in_data:
                rows.append([int(v) for v in line.split(",")])
    arr = np.array(rows, dtype=int)
    return arr[:, :-1], arr[:, -1]


def evaluate(name, model, X_test, y_test):
    """y: 1 = phishing, 0 = legitimate. Returns a metrics dict."""
    pred = model.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return {
        "model": name,
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
        "confusion_matrix": {
            "true_negatives": int(tn), "false_positives": int(fp),
            "false_negatives": int(fn), "true_positives": int(tp),
        },
    }


def main():
    X_all, y_raw = load_arff(ARFF_PATH)
    assert X_all.shape[1] == 30, f"expected 30 features, got {X_all.shape[1]}"

    keep_idx = [ALL_COLUMNS.index(name) for name in FEATURES]
    X = X_all[:, keep_idx]
    # UCI label: -1 = phishing, 1 = legitimate  ->  1 = phishing, 0 = legitimate
    y = (y_raw == -1).astype(int)

    n_phish = int(y.sum())
    print(f"Dataset: {len(y)} samples, {n_phish} phishing "
          f"({n_phish / len(y):.1%}), {len(y) - n_phish} legitimate")
    print(f"Features used ({len(FEATURES)}): {', '.join(FEATURES)}")
    print(f"Dropped ({30 - len(FEATURES)}): "
          + ", ".join(c for c in ALL_COLUMNS[:-1] if c not in FEATURES))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Split: {len(y_train)} train / {len(y_test)} test (stratified)")

    rf = RandomForestClassifier(
        n_estimators=200, random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    rf_metrics = evaluate("RandomForest", rf, X_test, y_test)

    lr = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
    )
    lr.fit(X_train, y_train)
    lr_metrics = evaluate("LogisticRegression", lr, X_test, y_test)

    for m in (rf_metrics, lr_metrics):
        cm = m["confusion_matrix"]
        print(f"\n{m['model']}: accuracy={m['accuracy']}  precision={m['precision']}  "
              f"recall={m['recall']}  f1={m['f1']}")
        print(f"  confusion matrix (phishing = positive): "
              f"TP={cm['true_positives']} FP={cm['false_positives']} "
              f"FN={cm['false_negatives']} TN={cm['true_negatives']}")

    # Informational comparison ONLY (not shipped): the same RandomForest
    # trained on all 30 UCI features, i.e. including page-content, WHOIS
    # and reputation features the live extractor cannot compute. This
    # quantifies what the dropped features cost; the shipped model is
    # the 9-feature one above.
    rf30 = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    Xtr30, Xte30, ytr30, yte30 = train_test_split(
        X_all, y, test_size=0.20, random_state=42, stratify=y
    )
    rf30.fit(Xtr30, ytr30)
    m30 = evaluate("RandomForest-30-features (reference only)", rf30, Xte30, yte30)
    print(f"\nReference (NOT shipped): all 30 features: accuracy={m30['accuracy']}  "
          f"precision={m30['precision']}  recall={m30['recall']}  f1={m30['f1']}")

    best_name, best_model, best_metrics = (
        ("RandomForest", rf, rf_metrics)
        if rf_metrics["f1"] >= lr_metrics["f1"]
        else ("LogisticRegression", lr, lr_metrics)
    )
    print(f"\nBest model: {best_name} (chosen by F1)")

    joblib.dump({"model": best_model, "features": FEATURES, "version": 1}, MODEL_PATH)

    report = {
        "dataset": "UCI Phishing Websites (archive.ics.uci.edu, dataset 327)",
        "samples_total": int(len(y)),
        "samples_phishing": n_phish,
        "samples_legitimate": int(len(y) - n_phish),
        "features_used": FEATURES,
        "n_features": len(FEATURES),
        "test_size": int(len(y_test)),
        "random_state": 42,
        "best_model": best_name,
        "random_forest": rf_metrics,
        "logistic_regression": lr_metrics,
        "reference_30_features": m30,
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2))
    FEATURES_PATH.write_text(json.dumps(FEATURES, indent=2))
    print(f"Saved: {MODEL_PATH}\n       {METRICS_PATH}\n       {FEATURES_PATH}")


if __name__ == "__main__":
    main()
