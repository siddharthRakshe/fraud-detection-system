import time

import gradio as gr

from streaming.metrics import get_metrics


def get_dashboard_data():

    data = get_metrics()

    latest = data.get("latest_transaction", {})

    # -------------------------
    # Basic metrics
    # -------------------------

    total = data["total_transactions"]
    fraud = data["actual_fraud"]
    legitimate = data["actual_legitimate"]

    precision = data["precision"]
    recall = data["recall"]
    f1 = data["f1_score"]

    tp = data["true_positive"]
    tn = data["true_negative"]
    fp = data["false_positive"]
    fn = data["false_negative"]


    # -------------------------
    # Latest transaction
    # -------------------------

    if latest:

        prediction = latest.get(
            "prediction",
            "N/A"
        )

        probability = latest.get(
            "fraud_probability",
            "N/A"
        )

        risk = latest.get(
            "risk_level",
            "N/A"
        )

        actual = latest.get(
            "actual",
            "N/A"
        )

    else:

        prediction = "Waiting..."
        probability = "N/A"
        risk = "N/A"
        actual = "N/A"


    # -------------------------
    # Dashboard
    # -------------------------

    dashboard = f"""
# 💳 Real-Time Fraud Detection Dashboard

## 📊 Transaction Overview

| Metric | Value |
|---|---:|
| Total Transactions | **{total}** |
| 🔴 Actual Fraud | **{fraud}** |
| 🟢 Actual Legitimate | **{legitimate}** |

---

## 🤖 Model Performance

| Metric | Value |
|---|---:|
| Precision | **{precision:.2%}** |
| Recall | **{recall:.2%}** |
| F1 Score | **{f1:.2%}** |

---

## 🎯 Confusion Matrix

| | Value |
|---|---:|
| True Positive (TP) | **{tp}** |
| True Negative (TN) | **{tn}** |
| False Positive (FP) | **{fp}** |
| False Negative (FN) | **{fn}** |

---

## ⚡ Latest Transaction

**Actual:** `{actual}`

**Prediction:** `{prediction}`

**Fraud Probability:** `{probability}`

**Risk Level:** `{risk}`

---

### 🔄 Dashboard updates automatically
"""

    return dashboard


# ==========================================
# GRADIO APPLICATION
# ==========================================

with gr.Blocks(
    title="Real-Time Fraud Monitoring"
) as demo:

    gr.Markdown(
        """
        # 💳 Real-Time Fraud Monitoring

        ### Kafka + XGBoost + FastAPI + SHAP
        """
    )

    dashboard_output = gr.Markdown(
        get_dashboard_data()
    )

    refresh_button = gr.Button(
        "🔄 Refresh Dashboard"
    )

    refresh_button.click(
        fn=get_dashboard_data,
        outputs=dashboard_output
    )

    # Automatic refresh
    timer = gr.Timer(
        value=2
    )

    timer.tick(
        fn=get_dashboard_data,
        outputs=dashboard_output
    )


demo.launch(
    server_name="127.0.0.1",
    server_port=7861
)