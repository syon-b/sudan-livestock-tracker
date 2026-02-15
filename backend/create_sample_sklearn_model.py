#!/usr/bin/env python3
"""
Create a sample sklearn model for testing the movement risk prediction pipeline

This creates a simple RandomForestClassifier trained on synthetic data
with the expected structure: {'model': ..., 'imputer': ..., 'features': [...]}
"""

import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer

# Create sample training data
print("Creating sample sklearn model for testing...")

# Features: ndvi_t_minus_1, ndvi_delta, water_distance_km
# Target: movement_risk (0 or 1)

# Generate synthetic training data
np.random.seed(42)
n_samples = 1000

# Features
ndvi_t_minus_1 = np.random.uniform(0.1, 0.9, n_samples)
ndvi_delta = np.random.uniform(-0.3, 0.3, n_samples)
water_distance_km = np.random.uniform(0.5, 15.0, n_samples)

X = np.column_stack([ndvi_t_minus_1, ndvi_delta, water_distance_km])

# Target: movement risk is higher when NDVI is low and water is far
# Simple rule: risk = 1 if (ndvi < 0.4 OR water_distance > 10)
y = ((ndvi_t_minus_1 < 0.4) | (water_distance_km > 10.0)).astype(int)

# Train model
print(f"Training on {n_samples} samples...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)
model.fit(X, y)

# Create imputer (for handling missing values)
imputer = SimpleImputer(strategy='mean')
imputer.fit(X)

# Feature names
features = ['ndvi_t_minus_1', 'ndvi_delta', 'water_distance_km']

# Package everything
model_data = {
    'model': model,
    'imputer': imputer,
    'features': features
}

# Save to pickle
output_path = 'models/cattle_movement_model.pkl'
with open(output_path, 'wb') as f:
    pickle.dump(model_data, f)

print(f"✓ Sample sklearn model saved to {output_path}")
print(f"  Model type: {type(model).__name__}")
print(f"  Features: {features}")
print(f"  Imputer: {type(imputer).__name__}")
print(f"  Training accuracy: {model.score(X, y):.2%}")

# Test prediction
test_X = np.array([[0.45, 0.0, 2.5]])  # Low risk
test_X_imputed = imputer.transform(test_X)
prediction = model.predict(test_X_imputed)[0]
proba = model.predict_proba(test_X_imputed)[0]

print(f"\nTest prediction:")
print(f"  Input: ndvi=0.45, delta=0.0, water=2.5km")
print(f"  Prediction: {prediction} (0=low risk, 1=high risk)")
print(f"  Probabilities: {proba}")

print("\n✓ Model creation complete!")
print("Run: python backend/test_sklearn_pipeline.py")
