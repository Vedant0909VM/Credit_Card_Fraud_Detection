# End-to-End Credit Card Fraud Detection System
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?style=flat&logo=fastapi&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Classifier-EC6C00?style=flat)
![Swagger UI](https://img.shields.io/badge/Swagger%20UI-Verified-85EA2D?style=flat&logo=swagger&logoColor=black)

An end-to-end machine learning pipeline and real-time REST API built to detect fraudulent credit card transactions under severe class imbalance (578:1 legitimate-to-fraud ratio).

## Model Performance (Unseen Test Set)

| Metric | Score | Notes |
| :--- | :---: | :--- |
| **PR-AUC** | **0.8081** | Primary evaluation metric for highly imbalanced fraud data |
| **ROC-AUC** | **0.9762** | Strong class separation across probability thresholds |
| **Fraud Recall** | **80%** | Catches 76 of 95 unseen test fraud cases |
| **Fraud Precision** | **69%** | Minimizes false-positive transaction blocks |

## Key Engineering Highlights
- **Leakage-Free Preprocessing:** Removed 1,081 exact duplicate rows prior to stratified train-test splitting (`80/20`) and fit `StandardScaler` (`Time`, `Amount`) strictly on training folds.
- **Imbalance Handling:** Trained a cost-sensitive **XGBoost** classifier using `scale_pos_weight` and `aucpr` evaluation rather than naive oversampling.
- **Production Inference API:** Serialized the model, scaler, feature schema, and decision threshold into a single `joblib` artifact served via **FastAPI** and **Uvicorn**.

## Project Structure
```text
├── models/
│   └── fraud_model.joblib    # Serialized XGBoost model, scaler & feature schema
├── notebooks/
│   └── eda.ipynb             # Class distribution, amount skew & correlation analysis
├── screenshots/
│   └── api_test.png          # Live API inference verification
├── src/
│   ├── __init__.py
│   ├── train.py              # Reproducible preprocessing, training & evaluation script
│   └── app.py                # FastAPI prediction microservice (/predict)
├── .gitignore
├── README.md
└── requirements.txt
```

## Live API Verification
![Live API Prediction Output](screenshots/api_test.png)
![FastAPI Swagger UI Prediction](screenshots/swagger_predict.png)

## How to Run Locally

1. **Clone the repository and install dependencies:**
   ```bash
   git clone [https://github.com/Vedant0909VM/credit-card-fraud-detection-ml.git](https://github.com/Vedant0909VM/credit-card-fraud-detection-ml.git)
   cd credit-card-fraud-detection-ml
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Start the live FastAPI prediction server:**
   ```bash
   uvicorn src.app:app --reload
   ```
   Open `http://127.0.0.1:8000/docs` in your browser to test `/predict` interactively.

3. **(Optional) Retrain the model from scratch:**
   Download `creditcard.csv` (ULB dataset) into `data/creditcard.csv` and run:
   ```bash
   python src/train.py
   ```
