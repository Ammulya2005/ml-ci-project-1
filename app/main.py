import joblib
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="ML CI Project API")

# Load trained model
model = joblib.load("models/model.pkl")


class PredictionInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


@app.get("/")
def home():
    return {"message": "ML CI Pipeline API is running"}


@app.post("/predict")
def predict(data: PredictionInput):
    features = [[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width
    ]]
    prediction = model.predict(features)[0]
    return {"prediction": int(prediction)}
