import os
import gradio as gr
import requests
import matplotlib.pyplot as plt


API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000/predict"
)


def create_shap_chart(top_features, prediction):
    """Create a horizontal SHAP contribution chart."""

    if not top_features:
        return None

    features = [
        item["feature"]
        for item in top_features
    ]

    impacts = [
        item["impact"]
        for item in top_features
    ]

    # Reverse for horizontal bar chart
    features = features[::-1]
    impacts = impacts[::-1]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.barh(
        features,
        impacts
    )

    ax.axvline(
        0,
        linewidth=1
    )

    ax.set_xlabel("SHAP Contribution")
    ax.set_ylabel("Feature")

    ax.set_title(
        f"Why the model predicted: {prediction}"
    )

    plt.tight_layout()

    return fig


def predict_fraud(
    time,
    v1, v2, v3, v4, v5, v6, v7, v8, v9, v10,
    v11, v12, v13, v14, v15, v16, v17, v18, v19, v20,
    v21, v22, v23, v24, v25, v26, v27, v28,
    amount
):

    payload = {
        "Time": time,
        "V1": v1,
        "V2": v2,
        "V3": v3,
        "V4": v4,
        "V5": v5,
        "V6": v6,
        "V7": v7,
        "V8": v8,
        "V9": v9,
        "V10": v10,
        "V11": v11,
        "V12": v12,
        "V13": v13,
        "V14": v14,
        "V15": v15,
        "V16": v16,
        "V17": v17,
        "V18": v18,
        "V19": v19,
        "V20": v20,
        "V21": v21,
        "V22": v22,
        "V23": v23,
        "V24": v24,
        "V25": v25,
        "V26": v26,
        "V27": v27,
        "V28": v28,
        "Amount": amount
    }

    try:

        response = requests.post(
            API_URL,
            json=payload,
            timeout=10
        )

        response.raise_for_status()

        result = response.json()

        prediction = result["prediction"]
        probability = result["fraud_probability"]
        risk = result["risk_level"]

        top_features = result.get(
            "top_features",
            []
        )

        explanation = "\n".join(
            [
                f"{item['feature']}: "
                f"{item['impact']:+.4f}"
                for item in top_features
            ]
        )

        # Create SHAP chart
        shap_chart = create_shap_chart(
            top_features,
            prediction
        )

        return (
            prediction,
            probability,
            risk,
            explanation,
            shap_chart
        )

    except requests.exceptions.RequestException as e:

        return (
            "API Error",
            str(e),
            "Unknown",
            "Could not connect to FastAPI.",
            None
        )


# ==========================================
# GRADIO UI
# ==========================================

with gr.Blocks(
    title="Real-Time Fraud Detection"
) as demo:

    gr.Markdown(
        """
        # 💳 Real-Time Fraud Detection System

        ### XGBoost + SMOTE + FastAPI + SHAP

        Detect fraudulent transactions using machine learning.
        """
    )

    # ======================================
    # INPUT + RESULTS
    # ======================================

    with gr.Row():

        # INPUTS
        with gr.Column():

            time = gr.Number(
                label="Transaction Time",
                value=0
            )

            amount = gr.Number(
                label="Transaction Amount",
                value=1
            )

        # RESULTS
        with gr.Column():

            prediction_output = gr.Textbox(
                label="Prediction"
            )

            probability_output = gr.Textbox(
                label="Fraud Probability"
            )

            risk_output = gr.Textbox(
                label="Risk Level"
            )

            explanation_output = gr.Textbox(
                label="Top SHAP Features",
                lines=6
            )

    # ======================================
    # MODEL FEATURES
    # ======================================

    gr.Markdown(
        "### Model Features"
    )

    features = []

    with gr.Row():

        for i in range(1, 15):

            features.append(
                gr.Number(
                    label=f"V{i}",
                    value=0
                )
            )

    with gr.Row():

        for i in range(15, 29):

            features.append(
                gr.Number(
                    label=f"V{i}",
                    value=0
                )
            )

    # ======================================
    # BUTTON
    # ======================================

    predict_button = gr.Button(
        "🔍 Predict Transaction",
        variant="primary"
    )

    # ======================================
    # SHAP CHART
    # ======================================

    gr.Markdown(
        "## 📊 Model Explainability"
    )

    shap_plot = gr.Plot(
        label="SHAP Feature Contributions"
    )

    # ======================================
    # CONNECT BUTTON
    # ======================================

    predict_button.click(

        fn=predict_fraud,

        inputs=[
            time,
            *features,
            amount
        ],

        outputs=[
            prediction_output,
            probability_output,
            risk_output,
            explanation_output,
            shap_plot
        ]
    )
import os

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860))
)