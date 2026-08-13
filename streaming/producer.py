import json
import random
import time

import pandas as pd
from kafka import KafkaProducer


# =========================
# CONFIG
# =========================

DATA_PATH = "data/raw/creditcard.csv"
TOPIC = "fraud-transactions"
KAFKA_SERVER = "localhost:9092"


# =========================
# LOAD DATASET
# =========================

print("📂 Loading dataset...")

df = pd.read_csv(DATA_PATH)

legitimate = df[df["Class"] == 0]
fraud = df[df["Class"] == 1]

print(f"✅ Dataset loaded: {df.shape}")
print(f"🟢 Legitimate: {len(legitimate)}")
print(f"🔴 Fraud: {len(fraud)}")


# =========================
# KAFKA PRODUCER
# =========================

producer = KafkaProducer(
    bootstrap_servers=KAFKA_SERVER,
    value_serializer=lambda value: json.dumps(value).encode("utf-8")
)


FEATURES = [
    "Time",
    "V1", "V2", "V3", "V4", "V5",
    "V6", "V7", "V8", "V9", "V10",
    "V11", "V12", "V13", "V14", "V15",
    "V16", "V17", "V18", "V19", "V20",
    "V21", "V22", "V23", "V24", "V25",
    "V26", "V27", "V28",
    "Amount"
]


def generate_transaction():

    # 5% fraud, 95% legitimate
    if random.random() < 0.05:

        row = fraud.sample(
            n=1,
            random_state=random.randint(0, 100000)
        ).iloc[0]

        actual_class = 1

    else:

        row = legitimate.sample(
            n=1,
            random_state=random.randint(0, 100000)
        ).iloc[0]

        actual_class = 0

    transaction = {
        feature: float(row[feature])
        for feature in FEATURES
    }

    # Simulator-only ground truth
    transaction["_actual_class"] = actual_class

    return transaction


print("\n🚀 Realistic Fraud Transaction Simulator Started")
print(f"📡 Topic: {TOPIC}")
print("⏱️ One transaction every 2 seconds\n")


try:

    while True:

        transaction = generate_transaction()

        actual_class = transaction["_actual_class"]

        producer.send(
            TOPIC,
            transaction
        )

        producer.flush()

        if actual_class == 1:
            print("🔴 FRAUD TRANSACTION GENERATED")
        else:
            print("🟢 LEGITIMATE TRANSACTION GENERATED")

        print(
            f"   Amount: ₹{transaction['Amount']:.2f}"
        )

        time.sleep(2)

except KeyboardInterrupt:

    print("\n🛑 Producer stopped.")

finally:

    producer.close()