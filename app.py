from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title="Weather Prediction API")

# Load model and scaler
model = joblib.load("weather_model.joblib")
scaler = joblib.load("scaler.joblib")


# Input schema
class WeatherInput(BaseModel):
    Location: float
    MinTemp: float
    MaxTemp: float
    Rainfall: float
    Evaporation: float
    Sunshine: float
    WindGustDir: float
    WindGustSpeed: float
    WindDir9am: float
    WindDir3pm: float
    WindSpeed9am: float
    WindSpeed3pm: float
    Humidity9am: float
    Humidity3pm: float
    Pressure9am: float
    Pressure3pm: float
    Cloud9am: float
    Cloud3pm: float
    Temp9am: float
    Temp3pm: float


@app.get("/")
def home():
    return {"message": "Weather Prediction API running"}


@app.post("/predict")
def predict(data: WeatherInput):
    
    input_data = np.array([[
        data.Location,
        data.MinTemp,
        data.MaxTemp,
        data.Rainfall,
        data.Evaporation,
        data.Sunshine,
        data.WindGustDir,
        data.WindGustSpeed,
        data.WindDir9am,
        data.WindDir3pm,
        data.WindSpeed9am,
        data.WindSpeed3pm,
        data.Humidity9am,
        data.Humidity3pm,
        data.Pressure9am,
        data.Pressure3pm,
        data.Cloud9am,
        data.Cloud3pm,
        data.Temp9am,
        data.Temp3pm
    ]])

    # scale
    scaled = scaler.transform(input_data)

    # predict
    prediction = model.predict(scaled)[0]

    return {
        "prediction": int(prediction)
    }