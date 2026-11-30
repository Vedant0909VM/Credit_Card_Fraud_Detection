import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
)
from xgboost import XGBClassifier


def main():
    # 1. Load dataset and remove exact duplicates to prevent train-test leakage
    df = pd.read_csv("data/creditcard.csv")
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Dataset loaded after deduplication: {df.shape[0]:,} rows")

    X = df.drop("Class", axis=1)
    y = df["Class"]

    # 2. Stratified split preserves the ~0.17% fraud ratio in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Standardize Time and Amount (fit strictly on training data)
    scaler = StandardScaler()
    cols_to_scale = ["Time", "Amount"]
    X_train[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
    X_test[cols_to_scale] = scaler.transform(X_test[cols_to_scale])

    # 4. Calculate imbalance ratio for cost-sensitive learning
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_weight = neg_count / pos_count
    print(f"Training class ratio (Legit:Fraud) = {scale_weight:.1f}:1")

    # 5. Train XGBoost classifier
    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_weight,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1,
    )
    print("Training XGBoost model...")
    model.fit(X_train, y_train)

    # 6. Evaluate on unseen test data
    y_probs = model.predict_proba(X_test)[:, 1]
    threshold = 0.5
    y_pred = (y_probs >= threshold).astype(int)

    pr_auc = average_precision_score(y_test, y_probs)
    roc_auc = roc_auc_score(y_test, y_probs)

    print("\n--- Test Set Evaluation ---")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Legitimate", "Fraud"]))
    print(f"PR-AUC Score:  {pr_auc:.4f}")
    print(f"ROC-AUC Score: {roc_auc:.4f}")

    # 7. Save model, scaler, feature order, and threshold
    os.makedirs("models", exist_ok=True)
    artifact_path = "models/fraud_model.joblib"
    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "features": list(X.columns),
            "threshold": threshold,
        },
        artifact_path,
    )
    print(f"\nSaved trained model artifact to {artifact_path}")


if __name__ == "__main__":
    main()