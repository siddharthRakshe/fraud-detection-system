import json
import requests

from kafka import KafkaConsumer
from streaming.metrics import update_metrics


# =========================
# CONFIG
# =========================

KAFKA_SERVER = "localhost:9092"
TOPIC = "fraud-transactions"

API_URL = "http://127.0.0.1:8000/predict"


# =========================
# METRICS
# =========================

total_transactions = 0

actual_fraud = 0
actual_legitimate = 0

predicted_fraud = 0
predicted_legitimate = 0

true_positive = 0
true_negative = 0
false_positive = 0
false_negative = 0


# =========================
# KAFKA CONSUMER
# =========================

consumer = KafkaConsumer(
    TOPIC,
    bootstrap_servers=KAFKA_SERVER,

    auto_offset_reset="latest",

    enable_auto_commit=True,

    group_id="fraud-evaluation-group",

    value_deserializer=lambda x: json.loads(
        x.decode("utf-8")
    )
)


print("🚀 Fraud Detection Consumer Started")
print(f"📡 Listening to: {TOPIC}")
print()


# =========================
# PROCESS TRANSACTIONS
# =========================

for message in consumer:

    transaction = message.value

    # --------------------------------
    # Get ground truth
    # --------------------------------

    actual_class = transaction.get(
        "_actual_class",
        None
    )

    if actual_class is None:

        print("⚠️ Ground truth missing")
        continue


    # --------------------------------
    # Remove ground truth
    # BEFORE sending to model
    # --------------------------------

    model_transaction = {
        key: value
        for key, value in transaction.items()
        if not key.startswith("_")
    }


    # --------------------------------
    # Send to FastAPI
    # --------------------------------

    try:

        response = requests.post(
            API_URL,
            json=model_transaction,
            timeout=5
        )

        response.raise_for_status()

        result = response.json()

    except requests.exceptions.RequestException as e:

        print(f"❌ API Error: {e}")
        continue


    # --------------------------------
    # Model prediction
    # --------------------------------

    prediction = result["prediction"]

    fraud_probability = result["fraud_probability"]

    risk_level = result["risk_level"]


    predicted_class = (
        1
        if prediction.lower() == "fraud"
        else 0
    )
    update_metrics(
    actual_class,
    predicted_class,
    result
)


    # --------------------------------
    # Update counters
    # --------------------------------

    total_transactions += 1


    if actual_class == 1:

        actual_fraud += 1

    else:

        actual_legitimate += 1


    if predicted_class == 1:

        predicted_fraud += 1

    else:

        predicted_legitimate += 1


    # --------------------------------
    # Confusion Matrix
    # --------------------------------

    if actual_class == 1 and predicted_class == 1:

        true_positive += 1

    elif actual_class == 0 and predicted_class == 0:

        true_negative += 1

    elif actual_class == 0 and predicted_class == 1:

        false_positive += 1

    elif actual_class == 1 and predicted_class == 0:

        false_negative += 1


    # --------------------------------
    # Metrics
    # --------------------------------

    precision = (
        true_positive /
        (true_positive + false_positive)
        if (true_positive + false_positive) > 0
        else 0
    )

    recall = (
        true_positive /
        (true_positive + false_negative)
        if (true_positive + false_negative) > 0
        else 0
    )

    f1 = (
        2 * precision * recall /
        (precision + recall)
        if (precision + recall) > 0
        else 0
    )


    # --------------------------------
    # Display transaction
    # --------------------------------

    print("=" * 65)

    print("📥 TRANSACTION")

    print(
        f"Actual: "
        f"{'FRAUD 🔴' if actual_class == 1 else 'LEGITIMATE 🟢'}"
    )

    print(
        f"Model:  "
        f"{prediction}"
    )

    print(
        f"Fraud Probability: "
        f"{fraud_probability}"
    )

    print(
        f"Risk Level: "
        f"{risk_level}"
    )


    # --------------------------------
    # Result
    # --------------------------------

    if actual_class == 1 and predicted_class == 1:

        print("✅ TRUE POSITIVE")

    elif actual_class == 0 and predicted_class == 0:

        print("✅ TRUE NEGATIVE")

    elif actual_class == 0 and predicted_class == 1:

        print("⚠️ FALSE POSITIVE")

    elif actual_class == 1 and predicted_class == 0:

        print("🚨 FALSE NEGATIVE — MISSED FRAUD")


    # --------------------------------
    # Real-time metrics
    # --------------------------------

    print()
    print("📊 REAL-TIME METRICS")
    print("-" * 30)

    print(
        f"Transactions: {total_transactions}"
    )

    print(
        f"Actual Fraud: {actual_fraud}"
    )

    print(
        f"Actual Legitimate: {actual_legitimate}"
    )

    print(
        f"Predicted Fraud: {predicted_fraud}"
    )

    print(
        f"Predicted Legitimate: {predicted_legitimate}"
    )

    print()

    print(
        f"TP: {true_positive}"
    )

    print(
        f"TN: {true_negative}"
    )

    print(
        f"FP: {false_positive}"
    )

    print(
        f"FN: {false_negative}"
    )

    print()

    print(
        f"Precision: {precision:.2%}"
    )

    print(
        f"Recall: {recall:.2%}"
    )

    print(
        f"F1 Score: {f1:.2%}"
    )