# kafka/metrics.py

import json
import threading
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

METRICS_FILE = Path("data/metrics.json")


# ============================================================
# RUNNING METRICS
# ============================================================

metrics = {
    "total_transactions": 0,

    "actual_fraud": 0,
    "actual_legitimate": 0,

    "predicted_fraud": 0,
    "predicted_legitimate": 0,

    "true_positive": 0,
    "true_negative": 0,
    "false_positive": 0,
    "false_negative": 0,

    "precision": 0.0,
    "recall": 0.0,
    "f1_score": 0.0,

    "latest_transaction": {}
}


# Thread safety
lock = threading.Lock()


# ============================================================
# SAVE METRICS TO JSON
# ============================================================

def save_metrics():

    METRICS_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        METRICS_FILE,
        "w"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=2
        )


# ============================================================
# UPDATE METRICS
# ============================================================

def update_metrics(
    actual_class,
    predicted_class,
    result
):

    with lock:

        # ----------------------------------------------------
        # Total transactions
        # ----------------------------------------------------

        metrics["total_transactions"] += 1


        # ----------------------------------------------------
        # Actual class
        # ----------------------------------------------------

        if actual_class == 1:

            metrics["actual_fraud"] += 1

        else:

            metrics["actual_legitimate"] += 1


        # ----------------------------------------------------
        # Predicted class
        # ----------------------------------------------------

        if predicted_class == 1:

            metrics["predicted_fraud"] += 1

        else:

            metrics["predicted_legitimate"] += 1


        # ----------------------------------------------------
        # Confusion Matrix
        # ----------------------------------------------------

        if actual_class == 1 and predicted_class == 1:

            metrics["true_positive"] += 1

        elif actual_class == 0 and predicted_class == 0:

            metrics["true_negative"] += 1

        elif actual_class == 0 and predicted_class == 1:

            metrics["false_positive"] += 1

        elif actual_class == 1 and predicted_class == 0:

            metrics["false_negative"] += 1


        # ----------------------------------------------------
        # Precision
        #
        # Precision = TP / (TP + FP)
        # ----------------------------------------------------

        tp = metrics["true_positive"]
        fp = metrics["false_positive"]

        if tp + fp > 0:

            metrics["precision"] = (
                tp / (tp + fp)
            )

        else:

            metrics["precision"] = 0.0


        # ----------------------------------------------------
        # Recall
        #
        # Recall = TP / (TP + FN)
        # ----------------------------------------------------

        fn = metrics["false_negative"]

        if tp + fn > 0:

            metrics["recall"] = (
                tp / (tp + fn)
            )

        else:

            metrics["recall"] = 0.0


        # ----------------------------------------------------
        # F1 Score
        #
        # F1 = 2 * Precision * Recall
        #      / (Precision + Recall)
        # ----------------------------------------------------

        precision = metrics["precision"]
        recall = metrics["recall"]

        if precision + recall > 0:

            metrics["f1_score"] = (
                2 * precision * recall
                / (precision + recall)
            )

        else:

            metrics["f1_score"] = 0.0


        # ----------------------------------------------------
        # Latest Transaction
        # ----------------------------------------------------

        metrics["latest_transaction"] = {

            "actual": (
                "Fraud"
                if actual_class == 1
                else "Legitimate"
            ),

            "prediction": result.get(
                "prediction",
                "Unknown"
            ),

            "fraud_probability": result.get(
                "fraud_probability",
                "0%"
            ),

            "risk_level": result.get(
                "risk_level",
                "Unknown"
            ),

            "top_features": result.get(
                "top_features",
                []
            )
        }


        # ----------------------------------------------------
        # Persist metrics
        # ----------------------------------------------------

        save_metrics()


# ============================================================
# GET METRICS
# ============================================================

def get_metrics():

    # --------------------------------------------------------
    # If metrics.json exists, read from it.
    # This allows another process such as Gradio
    # to access the consumer's metrics.
    # --------------------------------------------------------

    if METRICS_FILE.exists():

        try:

            with open(
                METRICS_FILE,
                "r"
            ) as file:

                return json.load(file)

        except (
            json.JSONDecodeError,
            OSError
        ):

            pass


    # --------------------------------------------------------
    # Otherwise return current in-memory metrics
    # --------------------------------------------------------

    with lock:

        return metrics.copy()