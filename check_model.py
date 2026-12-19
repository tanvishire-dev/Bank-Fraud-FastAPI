
import joblib
import pandas as pd
from pathlib import Path

# Step 1: Check model file
model_path = Path(__file__).with_name("model.pkl")

if not model_path.exists():
    print("ERROR: model.pkl file not found!")
    raise SystemExit(1)

# Step 2: Load model
model = joblib.load(model_path)
print("Model loaded successfully!")

# Step 3: Create sample transaction
sample = pd.DataFrame([{
    "amount": 40000,
    "transactions_last_hour": 10,
    "international": 1
}])

# Step 4: Make prediction
try:
    prediction = int(model.predict(sample)[0])
    probabilities = model.predict_proba(sample)[0]

    result = "Fraud" if prediction == 1 else "Not Fraud"
    probability = float(probabilities[prediction])

    print("\nPrediction successful!")
    print("Prediction:", prediction)
    print("Result:", result)
    print("Model probability:", round(probability, 4))

except Exception as error:
    print("\nPrediction failed!")
    print("Error type:", type(error).__name__)
    print("Error message:", error)

