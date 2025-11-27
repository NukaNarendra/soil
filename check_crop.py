import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import numpy as np

def check_label_predictability():
    try:
        df = pd.read_csv('Crop_recommendationV2.csv')
    except FileNotFoundError:
        print("Error: Crop_recommendationV2.csv not found.")
        return

    # Predict 'label' using all numeric features
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if 'soil_type' in numeric_cols:
        numeric_cols.remove('soil_type') # Remove soil_type from features just in case
    
    X = df[numeric_cols]
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Crop Prediction Accuracy: {acc:.4f}")

if __name__ == "__main__":
    check_label_predictability()
