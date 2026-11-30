from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Real-time transaction fraud scoring powered by XGBoost",
    version="1.0.0",
)

# Load trained model, scaler, feature order, and threshold
artifacts = joblib.load("models/fraud_model.joblib")
model = artifacts["model"]
scaler = artifacts["scaler"]
features = artifacts["features"]
threshold = artifacts["threshold"]


class Transaction(BaseModel):
    Time: float
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float


@app.get("/")
def health_check():
    return {"status": "healthy", "model_loaded": True, "threshold": threshold}


@app.post("/predict")
def predict_fraud(tx: Transaction):
    # Enforce exact training column order
    df = pd.DataFrame([tx.model_dump()])[features]
    df[["Time", "Amount"]] = scaler.transform(df[["Time", "Amount"]])

    prob = float(model.predict_proba(df)[0][1])
    is_fraud = bool(prob >= threshold)

    return {
        "fraud_probability": round(prob, 4),
        "threshold": threshold,
        "is_fraud": is_fraud,
        "status": "BLOCK_TRANSACTION" if is_fraud else "APPROVE_TRANSACTION",
    }