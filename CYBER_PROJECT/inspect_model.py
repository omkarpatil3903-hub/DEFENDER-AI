import pandas as pd
from joblib import load
import numpy as np

df = pd.read_csv('web_attacks_balanced.csv')

print("=== Label Distribution ===")
print(df['Label'].value_counts())

features = ['Flow Duration', 'Total Fwd Packets', 'Total Backward Packets', 'Total Length of Fwd Packets']

print("\n=== Feature stats by Label ===")
for label in df['Label'].unique():
    subset = df[df['Label'] == label][features]
    print(f"\n--- {label} ---")
    print(subset.describe().loc[['mean', 'min', 'max']])

# Load model and test predictions with sample data from each class
model = load("random_forest_model_4_features.joblib")
print("\n=== Model classes ===")
print(model.classes_)

print("\n=== Test predictions with real data from each label ===")
for label in df['Label'].unique():
    subset = df[df['Label'] == label][features]
    sample = subset.iloc[0:1].values
    pred = model.predict(sample)[0]
    print(f"Input from '{label}' row -> Predicted: '{pred}' | Values: {sample[0]}")

# Also try extreme values
print("\n=== Test with extreme/attack-like values ===")
test_cases = [
    [0, 0, 0, 0],
    [1000000, 500, 500, 100000],
    [100, 1000, 0, 50000],
    [5000000, 2, 2, 10],
]
for tc in test_cases:
    pred = model.predict(np.array([tc]))[0]
    print(f"Input: {tc} -> Predicted: '{pred}'")
