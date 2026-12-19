"""Phishing Website Detector API.

Endpoints:
  GET  /health    -- status + loaded model info
  POST /predict   -- {"url": "..."} -> verdict, confidence, risk score,
                     human-readable risk factors

The model is a RandomForest trained on 10 URL-only features (see
ml/features.py). It predicts from the raw URL string alone -- no page
fetch, no DNS, no external service.
"""

from __future__ import annotations

import sys
from pathlib import Path
from urllib.parse import urlparse

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ml"))
from features import FEATURES, extract_feature_vector, risk_factors  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "ml" / "model.joblib"

app = FastAPI(title="Phishing Website Detector", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_bundle = joblib.load(MODEL_PATH)
MODEL = _bundle["model"]
MODEL_NAME = "RandomForest"


class PredictRequest(BaseModel):
    url: str


class PredictResponse(BaseModel):
    verdict: str  # "phishing" | "legitimate"
    confidence: float  # 0..1, probability of the predicted class
    risk_score: int  # 0..100, probability the URL is phishing
    risk_factors: list
    model: str
    features_used: int


def validate_url(raw: str) -> str:
    """Reject empty / non-URL input; assume https:// if no scheme."""
    if raw is None or not str(raw).strip():
        raise HTTPException(status_code=400, detail="URL must not be empty")
    url = str(raw).strip()
    if len(url) > 2048:
        raise HTTPException(status_code=400, detail="URL is too long")
    if "://" not in url:
        url = "https://" + url
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise HTTPException(
            status_code=400, detail="Only http:// and https:// URLs are supported"
        )
    host = parsed.hostname
    if not host:
        raise HTTPException(status_code=400, detail="URL has no host name")
    if " " in url:
        raise HTTPException(status_code=400, detail="URL must not contain spaces")
    return url


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "features": len(FEATURES),
        "features_used": FEATURES,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    url = validate_url(req.url)
    vector = extract_feature_vector(url)
    proba = MODEL.predict_proba([vector])[0]
    # Class order is [legitimate (0), phishing (1)].
    classes = list(MODEL.classes_)
    p_phish = float(proba[classes.index(1)])
    p_legit = 1.0 - p_phish
    is_phishing = p_phish >= 0.5
    return PredictResponse(
        verdict="phishing" if is_phishing else "legitimate",
        confidence=round(p_phish if is_phishing else p_legit, 4),
        risk_score=int(round(p_phish * 100)),
        risk_factors=risk_factors(url) if is_phishing else [],
        model=MODEL_NAME,
        features_used=len(FEATURES),
    )
