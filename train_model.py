
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Generate sample bank transaction data
np.random.seed(42)

n = 2000

data = pd.DataFrame({
    "amount": np.random.uniform(100, 50000, n),
    "transactions_last_hour": np.random.randint(1, 15, n),
    "international": np.random.randint(0, 2, n)
})

# Create synthetic labels for learning
risk_score = (
    (data["amount"] > 25000).astype(int)
    + (data["transactions_last_hour"] > 8).astype(int)
    + data["international"]
)

data["fraud"] = (risk_score >= 2).astype(int)

# Input features and target
X = data[
    ["amount", "transactions_last_hour", "international"]
]

y = data["fraud"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create ML pipeline
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

# Train model
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

print("Model Training Completed!")
print("Accuracy:", accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Save trained model
joblib.dump(model, "model.pkl")

print("\nModel saved successfully as model.pkl")
