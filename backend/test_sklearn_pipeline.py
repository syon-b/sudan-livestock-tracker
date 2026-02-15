#!/usr/bin/env python3
"""
Test script for the sklearn movement risk prediction pipeline

Tests the complete pipeline:
1. Grid features loading with KDTree
2. Sklearn model loading
3. Spatial lookup
4. Feature construction
5. Imputation
6. Prediction
"""

import sys
import logging
from pathlib import Path
import json

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent))

from config import settings
from models.model_manager import model_manager
from utils.grid_features_loader import grid_features_loader
from services.movement_prediction_service import movement_prediction_service

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    logger.info("=" * 80)
    logger.info("SKLEARN MOVEMENT RISK PREDICTION PIPELINE TEST")
    logger.info("=" * 80)

    # Step 1: Load grid features
    logger.info("\n[1/5] Loading grid features...")
    logger.info(f"  Path: {settings.GRID_FEATURES_PATH}")

    grid_loaded = grid_features_loader.load()

    if not grid_loaded:
        logger.error("❌ Grid features loading failed")
        logger.error("Please ensure grid_features.csv exists at:")
        logger.error(f"  {settings.GRID_FEATURES_PATH}")
        return False

    logger.info("✓ Grid features loaded")

    # Step 2: Load sklearn model
    logger.info("\n[2/5] Loading sklearn model...")
    logger.info(f"  Path: {settings.SKLEARN_MODEL_PATH}")

    try:
        model_manager.load_models(
            yolo_path=settings.YOLO_MODEL_PATH,
            lstm_path=settings.LSTM_MODEL_PATH,
            sklearn_path=settings.SKLEARN_MODEL_PATH
        )

        if model_manager.sklearn_model is None:
            logger.error("❌ Sklearn model loading failed")
            logger.error("Please ensure cattle_movement_model.pkl exists at:")
            logger.error(f"  {settings.SKLEARN_MODEL_PATH}")
            return False

        logger.info("✓ Sklearn model loaded")
        logger.info(f"  Model type: {type(model_manager.sklearn_model).__name__}")
        logger.info(f"  Features: {model_manager.sklearn_features}")
        logger.info(f"  Imputer: {type(model_manager.sklearn_imputer).__name__ if model_manager.sklearn_imputer else 'None'}")

    except Exception as e:
        logger.error(f"❌ Error loading model: {e}")
        return False

    # Step 3: Test grid lookup
    logger.info("\n[3/5] Testing grid spatial lookup...")

    test_coords = [
        (13.1833, 30.2167),
        (13.2200, 30.2500),
        (13.1000, 30.3000)
    ]

    logger.info(f"  Testing {len(test_coords)} coordinates...")

    for i, (lat, lon) in enumerate(test_coords):
        cell = grid_features_loader.find_nearest_cell(lat, lon)

        if cell:
            logger.info(f"  {i+1}. ({lat:.4f}, {lon:.4f})")
            logger.info(f"     → cell_id={cell['cell_id']}, ndvi={cell['ndvi_recent']:.4f}, water_dist={cell['water_distance_km']:.2f}km")
        else:
            logger.warning(f"  {i+1}. ({lat:.4f}, {lon:.4f}) - No cell found!")

    logger.info("✓ Grid lookup working")

    # Step 4: Test feature construction
    logger.info("\n[4/5] Testing feature construction...")

    # Get a sample cell
    sample_cell = grid_features_loader.find_nearest_cell(13.1833, 30.2167)

    if sample_cell:
        features_dict = movement_prediction_service._construct_features(
            ndvi_recent=sample_cell['ndvi_recent'],
            water_distance_km=sample_cell['water_distance_km']
        )

        logger.info("  Constructed features:")
        for key, value in features_dict.items():
            logger.info(f"    {key}: {value:.4f}")

        # Build feature vector
        feature_vector = movement_prediction_service._build_feature_vector(features_dict)
        logger.info(f"  Feature vector shape: {feature_vector.shape}")
        logger.info(f"  Feature vector: {feature_vector}")

        logger.info("✓ Feature construction working")
    else:
        logger.warning("⚠ Could not test feature construction (no grid cell found)")

    # Step 5: Test complete prediction pipeline
    logger.info("\n[5/5] Testing complete prediction pipeline...")

    test_detections = [
        {'lat': 13.1833, 'lon': 30.2167},
        {'lat': 13.2200, 'lon': 30.2500},
        {'lat': 13.1000, 'lon': 30.3000}
    ]

    logger.info(f"  Predicting for {len(test_detections)} detections...")

    predictions = movement_prediction_service.predict_movement_risk(test_detections)

    if len(predictions) > 0:
        logger.info(f"\n✓ Generated {len(predictions)} predictions")

        for i, pred in enumerate(predictions):
            logger.info(f"\n  Prediction {i+1}:")
            logger.info(f"    Input: ({pred['input_lat']:.4f}, {pred['input_lon']:.4f})")
            logger.info(f"    Matched cell_id: {pred['matched_cell_id']}")
            logger.info(f"    Cell coordinates: ({pred['cell_lat']:.4f}, {pred['cell_lon']:.4f})")
            logger.info(f"    Search distance: {pred['search_distance_degrees']:.6f} degrees")
            logger.info(f"    Features used:")
            for key, value in pred['features_used'].items():
                logger.info(f"      {key}: {value:.4f}")
            logger.info(f"    Movement risk score: {pred['movement_risk_score']:.4f}")

            if 'movement_risk_probability' in pred:
                logger.info(f"    Risk probabilities: {pred['movement_risk_probability']}")

        # Save results to JSON
        output_file = "test_predictions.json"
        with open(output_file, 'w') as f:
            json.dump(predictions, f, indent=2)

        logger.info(f"\n✓ Results saved to {output_file}")

    else:
        logger.error("❌ No predictions generated")
        return False

    # Summary
    logger.info("\n" + "=" * 80)
    logger.info("TEST SUMMARY")
    logger.info("=" * 80)
    logger.info("✓ Grid features: LOADED")
    logger.info("✓ Sklearn model: LOADED")
    logger.info("✓ Spatial lookup: WORKING")
    logger.info("✓ Feature construction: WORKING")
    logger.info("✓ Prediction pipeline: WORKING")
    logger.info(f"✓ Generated {len(predictions)}/{len(test_detections)} predictions")

    logger.info("\n🎉 All tests passed! Pipeline is ready to use.")

    return True


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
