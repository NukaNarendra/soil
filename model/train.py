import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

# Ensure model directory exists
os.makedirs('model', exist_ok=True)

def train_model():
    print("Loading dataset...")
    try:
        df = pd.read_csv('Crop_recommendationV2.csv')
    except FileNotFoundError:
        print("Error: Crop_recommendationV2.csv not found.")
        return

    # Use ONLY the features available in the UI
    feature_cols = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall', 'soil_moisture']
    target_col = 'label'
    
    print(f"Features ({len(feature_cols)}): {feature_cols}")
    print(f"Target: {target_col}")
    
    X = df[feature_cols]
    y = df[target_col]
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Model Training
    print("Training Random Forest Classifier on Crops (8 features)...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train_scaled, y_train)
    
    # Evaluation
    y_pred = clf.predict(X_test_scaled)
    print("Model Evaluation:")
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    
    # Save artifacts
    print("Saving model and scaler...")
    joblib.dump(clf, 'model/soil_classifier.joblib')
    joblib.dump(scaler, 'model/scaler.joblib')
    joblib.dump(feature_cols, 'model/features.joblib')
    print("Done.")

if __name__ == "__main__":
    train_model()
