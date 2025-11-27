from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np
import os

app = FastAPI(title="Soil Type Classification API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model and scaler
try:
    model = joblib.load("model/soil_classifier.joblib")
    scaler = joblib.load("model/scaler.joblib")
    features_list = joblib.load("model/features.joblib")
    print("Model and scaler loaded successfully.")
except Exception as e:
    print(f"Error loading model/scaler: {e}")
    model = None
    scaler = None
    features_list = []

class SoilFeatures(BaseModel):
    N: float
    P: float
    K: float
    temperature: float
    humidity: float
    ph: float
    rainfall: float
    soil_moisture: float

@app.post("/predict")
async def predict_soil_type(features: SoilFeatures):
    if model is None or scaler is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Prepare input data
        input_data = np.array([[
            features.N, 
            features.P, 
            features.K, 
            features.temperature, 
            features.humidity, 
            features.ph, 
            features.rainfall, 
            features.soil_moisture
        ]])
        
        # Scale features
        input_scaled = scaler.transform(input_data)
        
        # Predict
        # The model now predicts the Soil Type directly (e.g., 'Clayey', 'Loamy')
        prediction = model.predict(input_scaled)[0]
        probabilities = model.predict_proba(input_scaled)[0]
        
        # Get confidence score
        class_index = list(model.classes_).index(prediction)
        confidence = float(probabilities[class_index])
        
        return {
            "soil_type": prediction, # Direct prediction
            "confidence": confidence,
            "probabilities": {cls: float(prob) for cls, prob in zip(model.classes_, probabilities)}
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Serve static files (Frontend)
app.mount("/", StaticFiles(directory="app/static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
