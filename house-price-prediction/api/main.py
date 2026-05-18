import json
import logging
import sys
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from predict import predict_price  # noqa: E402

app = FastAPI(
    title="House Price Predictor API",
    description="Predict house prices from housing features",
    version="1.0.0",
)

logger = logging.getLogger("uvicorn.error")


@app.on_event("startup")
def log_docs_url():
    logger.info("API docs: http://127.0.0.1:8000/docs")


class HouseFeatures(BaseModel):
    area: int = Field(..., ge=500, le=20000)
    bedrooms: int = Field(..., ge=1, le=10)
    bathrooms: int = Field(..., ge=1, le=5)
    stories: int = Field(..., ge=1, le=5)
    parking: int = Field(..., ge=0, le=5)
    mainroad: Literal["yes", "no"]
    guestroom: Literal["yes", "no"]
    basement: Literal["yes", "no"]
    hotwaterheating: Literal["yes", "no"]
    airconditioning: Literal["yes", "no"]
    prefarea: Literal["yes", "no"]
    furnishingstatus: Literal["furnished", "semi-furnished", "unfurnished"]


class PredictionResponse(BaseModel):
    price: float
    currency: str = "INR"


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: HouseFeatures):
    try:
        price = predict_price(features.model_dump())
        return PredictionResponse(price=price)
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Model not found. Run `python src/train_model.py` from the project root.",
        )


@app.get("/metrics")
def metrics():
    metrics_path = ROOT / "models" / "metrics.json"
    if not metrics_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Metrics not found. Train the model first.",
        )
    return json.loads(metrics_path.read_text())
