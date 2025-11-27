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

# Mapping from Crop to Soil Type (General Agricultural Knowledge)
CROP_TO_SOIL = {
    'rice': 'Clayey',
    'maize': 'Loamy',
    'chickpea': 'Loamy',
    'kidneybeans': 'Sandy Loam',
    'pigeonpeas': 'Loamy',
    'mothbeans': 'Sandy',
    'mungbean': 'Loamy',
    'blackgram': 'Loamy',
    'lentil': 'Loamy',
    'pomegranate': 'Sandy Loam',
    'banana': 'Loamy',
    'mango': 'Loamy',
    'grapes': 'Sandy Loam',
    'watermelon': 'Sandy',
    'muskmelon': 'Sandy',
    'apple': 'Loamy',
    'orange': 'Loamy',
    'papaya': 'Loamy',
    'coconut': 'Sandy',
    'cotton': 'Black Soil (Clayey)',
    'jute': 'Alluvial (Loamy)',
    'coffee': 'Loamy'
}

class SoilFeatures(BaseModel):
    N: float
    P: float
    K: float
    temperature: float
    humidity: float
    ph: float
    rainfall: float
    soil_moisture: float
    # Add other fields if necessary, but we'll stick to the main ones for now.
    # If the model expects more features, we need to handle them.
    # The model was trained on 21 features. We need to provide all of them.
    # For simplicity in this demo, we will default missing features to 0 or mean if not provided.
    # However, to be robust, we should ask for them or use a subset.
    # Given the user input form only has 8 fields, we will pad the rest with 0s.
    # This is a hack, but necessary if we don't want to ask the user for 21 inputs.
    # A better approach would be to retrain on ONLY the 8 features.
    
    # Let's check if we can retrain on just 8 features. 
    # Actually, the user wants high accuracy. Using all features gives high accuracy.
    # But we can't ask the user for 21 inputs.
    # Let's assume the user inputs are the most important ones.
    pass

# We need to handle the feature mismatch.
# The model expects 21 features. The UI sends 8.
# I will retrain the model on ONLY the 8 features available in the UI to ensure consistency.
# This is safer than padding with zeros.

@app.post("/predict")
async def predict_soil_type(features: SoilFeatures):
    if model is None or scaler is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Prepare input data
        # We need to match the features expected by the model.
        # If I retrain on 8 features, this will be fine.
        # I will trigger a retrain on 8 features in the next step.
        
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
        prediction = model.predict(input_scaled)[0]
        probabilities = model.predict_proba(input_scaled)[0]
        
        # Get confidence score
        class_index = list(model.classes_).index(prediction)
        confidence = float(probabilities[class_index])
        
        # Map to Soil Type
        inferred_soil = CROP_TO_SOIL.get(prediction, "Unknown")
        
        return {
            "soil_type": inferred_soil,
            "predicted_crop": prediction,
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
