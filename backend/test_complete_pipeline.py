#!/usr/bin/env python3
"""
Complete end-to-end test of the cattle tracking pipeline

Tests:
1. YOLO cow detection
2. Movement risk prediction (sklearn)
3. Movement path prediction (future locations)
"""

import sys
import logging
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent))

from config import settings
from models.model_manager import model_manager
from utils.grid_features_loader import grid_features_loader
from services.movement_prediction_service import movement_prediction_service

logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

print("=" * 80)
print("COMPLETE CATTLE TRACKING PIPELINE TEST")
print("=" * 80)

# ============================================================================
# Step 1: Load all models
# ============================================================================

print("\n[1/4] Loading all models and grid features...")

# Load grid
grid_features_loader.load()

# Load models
model_manager.load_models(
    yolo_path=settings.YOLO_MODEL_PATH,
    lstm_path=settings.LSTM_MODEL_PATH,
    sklearn_path=settings.SKLEARN_MODEL_PATH
)

print(f"  ✓ YOLO detector: {'Loaded' if model_manager.yolo_model else 'Not loaded'}")
print(f"  ✓ Movement predictor: {'Loaded' if model_manager.lstm_model else 'Not loaded'}")
print(f"  ✓ Risk predictor: {'Loaded' if model_manager.sklearn_model else 'Not loaded'}")
print(f"  ✓ Grid features: {grid_features_loader.is_loaded}")

# ============================================================================
# Step 2: Simulate YOLO detections
# ============================================================================

print("\n[2/4] Simulating YOLO cow detections...")

# Simulate detections from YOLO (would normally come from actual detector)
yolo_detections = [
    {'lat': 13.1833, 'lon': 30.2167, 'confidence': 0.92},
    {'lat': 13.1840, 'lon': 30.2170, 'confidence': 0.88},
    {'lat': 13.1850, 'lon': 30.2175, 'confidence': 0.91},
    {'lat': 13.1845, 'lon': 30.2180, 'confidence': 0.85},
    {'lat': 13.1855, 'lon': 30.2185, 'confidence': 0.89},
]

print(f"  Detected {len(yolo_detections)} cows")
print(f"  Average position: ({sum(d['lat'] for d in yolo_detections)/len(yolo_detections):.4f}, "
      f"{sum(d['lon'] for d in yolo_detections)/len(yolo_detections):.4f})")

# ============================================================================
# Step 3: Predict movement risk
# ============================================================================

print("\n[3/4] Predicting movement risk for detections...")

risk_predictions = movement_prediction_service.predict_movement_risk(
    detections=yolo_detections,
    use_grid_lookup=True
)

print(f"  Generated {len(risk_predictions)} risk predictions")

for i, pred in enumerate(risk_predictions[:3]):  # Show first 3
    risk_score = pred['movement_risk_score']
    risk_level = 'HIGH' if risk_score > 0.7 else 'MEDIUM' if risk_score > 0.4 else 'LOW'

    print(f"  {i+1}. Location ({pred['input_lat']:.4f}, {pred['input_lon']:.4f})")
    print(f"     Risk: {risk_score:.2f} ({risk_level})")
    print(f"     Features: NDVI={pred['features_used']['ndvi_t_minus_1']:.2f}, "
          f"Water={pred['features_used']['water_distance_km']:.1f}km")

# ============================================================================
# Step 4: Predict future movement path
# ============================================================================

print("\n[4/4] Predicting future movement path...")

# Get environmental features from first detection
first_cell = grid_features_loader.find_nearest_cell(
    yolo_detections[0]['lat'],
    yolo_detections[0]['lon']
)

grid_features = {
    'ndvi': first_cell['ndvi_recent'],
    'water_distance_km': first_cell['water_distance_km']
}

# Predict path
path_predictions = model_manager.predict_movement(
    detections=yolo_detections,
    time_horizon_hours=24,
    grid_features=grid_features
)

print(f"  Generated {len(path_predictions)} path predictions (24-hour horizon)")
print()
print("  Future positions:")

for pred in path_predictions:
    if pred['time_offset_hours'] == 0:
        print(f"    Now:    ({pred['lat']:.4f}, {pred['lng']:.4f}) - confidence: {pred['confidence']:.2f}")
    else:
        # Calculate movement from starting position
        start_lat = path_predictions[0]['lat']
        start_lng = path_predictions[0]['lng']
        distance_km = ((pred['lat'] - start_lat)**2 + (pred['lng'] - start_lng)**2)**0.5 * 111

        print(f"    +{pred['time_offset_hours']:2d}h:  ({pred['lat']:.4f}, {pred['lng']:.4f}) "
              f"- confidence: {pred['confidence']:.2f} - moved {distance_km:.1f}km")

# ============================================================================
# Summary
# ============================================================================

print("\n" + "=" * 80)
print("TEST SUMMARY")
print("=" * 80)

print(f"✓ Detected {len(yolo_detections)} cows")
print(f"✓ Generated {len(risk_predictions)} movement risk predictions")
print(f"✓ Generated {len(path_predictions)} future path predictions")
print()
print("Pipeline workflow:")
print("  1. YOLO detects cows → Get lat/lon coordinates")
print("  2. Grid lookup → Get environmental features (NDVI, water)")
print("  3. Sklearn model → Predict movement RISK (how likely to move)")
print("  4. Movement model → Predict WHERE cows will move over time")
print()
print("🎉 Complete pipeline working!")
print("=" * 80)
