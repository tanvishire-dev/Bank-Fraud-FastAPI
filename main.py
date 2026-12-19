
from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import pandas as pd

from pathlib import Path

app = FastAPI(
    title="Bank Fraud Detection API",
    description="Machine Learning based transaction prediction",
    version="1.0"
)

# Load trained ML model
model_path = Path(__file__).with_name("model.pkl")
model = joblib.load(model_path)


# Input validation
class Transaction(BaseModel):

    amount: float = Field(gt=0)

    transactions_last_hour: int = Field(ge=1, le=100)

    international: int = Field(ge=0, le=1)


# Home endpoint
@app.get("/")
def home():

    return {
        "message": "Welcome to Bank Fraud Detection API"
    }


# Prediction endpoint
@app.post("/predict")
def predict_fraud(transaction: Transaction):

    # Convert input into DataFrame
    input_data = pd.DataFrame(
        [{
            "amount": transaction.amount,
            "transactions_last_hour":
                transaction.transactions_last_hour,
            "international": transaction.international
        }]
    )

    # Predict transaction
    prediction = int(model.predict(input_data)[0])

    # Get model probability
    probability = float(
        model.predict_proba(input_data)[0][prediction]
    )

    if prediction == 1:
        result = "Fraud"
    else:
        result = "Not Fraud"

    return {
        "prediction": prediction,
        "result": result,
        "model_probability": round(probability, 4),
        "message": "Prediction completed successfully"
    }
