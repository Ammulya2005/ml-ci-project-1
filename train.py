import os
import json
import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Create models directory if not exists
os.makedirs("models", exist_ok=True)

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# Save model
joblib.dump(model, "models/model.pkl")

# Save metrics
metrics = {"accuracy": accuracy}
with open("models/metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("Model trained successfully")
print(f"Accuracy: {accuracy:.4f}")
