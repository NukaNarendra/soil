import pandas as pd

df = pd.read_csv('Crop_recommendationV2.csv')
print("Columns:", df.columns.tolist())
print("\nUnique Soil Types:", df['soil_type'].unique())
print("\nUnique Labels (Crops):", df['label'].unique())
print("\nMissing values:\n", df.isnull().sum())
print("\nCorrelation with soil_type:\n", df.corr(numeric_only=True)['soil_type'].sort_values(ascending=False))
