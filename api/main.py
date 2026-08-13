from fastapi import FastAPI

from api.schemas import Transaction
from api.predictor import predict_transaction

app = FastAPI(
    title="Fraud Detection API",
    version="1.0"
)


@app.get("/")
def home():
    return {
        "message": "Fraud Detection API is running!"
    }


@app.post("/predict")
def predict(transaction: Transaction):

    result = predict_transaction(
        transaction.model_dump()
    )

    return result