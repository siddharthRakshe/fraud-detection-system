import pandas as pd

from api.model_loader import model, scaler, explainer


def predict_transaction(transaction):

    data = pd.DataFrame([transaction])

    # Scale Time and Amount
    data[["Time", "Amount"]] = scaler.transform(
        data[["Time", "Amount"]]
    )

    # Prediction probability
    probability = float(
        model.predict_proba(data)[0][1]
    )

    prediction = (
        "Fraud"
        if probability >= 0.5
        else "Legitimate"
    )

    # Risk level
    if probability < 0.30:
        risk = "Low"
    elif probability < 0.70:
        risk = "Medium"
    else:
        risk = "High"

    # SHAP explanation
    shap_values = explainer.shap_values(data)

    feature_names = data.columns.tolist()

    contributions = dict(
        zip(
            feature_names,
            shap_values[0]
        )
    )

    # Sort by absolute contribution
    top_features = sorted(
        contributions.items(),
        key=lambda x: abs(x[1]),
        reverse=True
    )[:5]

    explanation = [
        {
            "feature": feature,
            "impact": round(float(value), 4)
        }
        for feature, value in top_features
    ]

    return {
        "prediction": prediction,
        "fraud_probability": f"{probability * 100:.2f}%",
        "risk_level": risk,
        "top_features": explanation
    }