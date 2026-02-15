"""
Cattle movement prediction service using trained sklearn model

This service:
1. Accepts cattle detections (lat/lon from YOLO)
2. Looks up grid features using KDTree
3. Constructs feature vectors for the sklearn model
4. Applies imputer
5. Predicts movement risk scores

IMPORTANT: The model is NOT retrained. Lat/lon are ONLY used for grid lookup.
"""

import numpy as np
from typing import List, Dict, Any, Optional
import logging

from models.model_manager import model_manager
from utils.grid_features_loader import grid_features_loader

logger = logging.getLogger(__name__)


class MovementPredictionService:
    """
    Service for predicting cattle movement risk using sklearn model

    The prediction pipeline:
    1. Grid lookup: Find nearest cell in grid_features.csv
    2. Feature construction: Build feature vector from grid data
    3. Imputation: Apply stored imputer
    4. Prediction: Use trained sklearn model
    """

    def __init__(self):
        """Initialize service"""
        pass

    def predict_movement_risk(
        self,
        detections: List[Dict[str, float]],
        use_grid_lookup: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Predict movement risk for cattle detections

        Args:
            detections: List of dicts with 'lat' and 'lon' keys
            use_grid_lookup: If True, use grid features; if False, use defaults

        Returns:
            List of prediction results with risk scores
        """
        if not model_manager.sklearn_model:
            logger.error("Sklearn model not loaded. Cannot predict movement risk.")
            return []

        if not grid_features_loader.is_loaded and use_grid_lookup:
            logger.error("Grid features not loaded. Cannot perform grid lookup.")
            return []

        results = []

        try:
            for detection in detections:
                lat = detection.get('lat')
                lon = detection.get('lon')

                if lat is None or lon is None:
                    logger.warning(f"Detection missing lat/lon: {detection}")
                    continue

                # Predict for this detection
                prediction = self._predict_single(lat, lon, use_grid_lookup)

                if prediction:
                    results.append(prediction)

            logger.info(f"Generated {len(results)} movement risk predictions")

        except Exception as e:
            logger.error(f"Error in batch prediction: {e}")
            logger.exception("Full error:")

        return results

    def _predict_single(
        self,
        lat: float,
        lon: float,
        use_grid_lookup: bool = True
    ) -> Optional[Dict[str, Any]]:
        """
        Predict movement risk for a single location

        Args:
            lat: Latitude
            lon: Longitude
            use_grid_lookup: Whether to use grid features

        Returns:
            Prediction result dict
        """
        try:
            # Step 1: Grid lookup (ONLY for feature extraction, NOT passed to model)
            if use_grid_lookup:
                cell_data = grid_features_loader.find_nearest_cell(lat, lon)

                if not cell_data:
                    logger.warning(f"No grid cell found for ({lat}, {lon})")
                    return None

                cell_id = int(cell_data['cell_id'])
                cell_lat = float(cell_data['lat'])
                cell_lon = float(cell_data['lon'])
                ndvi_recent = float(cell_data['ndvi_recent'])
                water_distance_km = float(cell_data['water_distance_km'])
                search_distance = float(cell_data.get('search_distance_degrees', 0))

            else:
                # Use defaults if grid lookup disabled
                cell_id = -1
                cell_lat = lat
                cell_lon = lon
                ndvi_recent = 0.5  # Default NDVI
                water_distance_km = 5.0  # Default water distance
                search_distance = 0.0

            # Step 2: Construct feature vector
            features_dict = self._construct_features(
                ndvi_recent=ndvi_recent,
                water_distance_km=water_distance_km
            )

            # Step 3: Build feature array in correct order
            feature_vector = self._build_feature_vector(features_dict)

            # Step 4: Apply imputer if available
            if model_manager.sklearn_imputer:
                feature_vector_imputed = model_manager.sklearn_imputer.transform(
                    feature_vector.reshape(1, -1)
                )
            else:
                feature_vector_imputed = feature_vector.reshape(1, -1)

            # Step 5: Predict using sklearn model
            # NOTE: Lat/lon are NOT passed to model - only grid features
            risk_score = model_manager.sklearn_model.predict(feature_vector_imputed)[0]

            # Try to get probability if classifier supports it
            try:
                if hasattr(model_manager.sklearn_model, 'predict_proba'):
                    risk_proba = model_manager.sklearn_model.predict_proba(feature_vector_imputed)[0]
                else:
                    risk_proba = None
            except:
                risk_proba = None

            # Build result
            result = {
                'input_lat': float(lat),
                'input_lon': float(lon),
                'matched_cell_id': cell_id,
                'cell_lat': float(cell_lat),
                'cell_lon': float(cell_lon),
                'search_distance_degrees': float(search_distance),
                'features_used': features_dict,
                'movement_risk_score': float(risk_score)
            }

            if risk_proba is not None:
                result['movement_risk_probability'] = risk_proba.tolist()

            return result

        except Exception as e:
            logger.error(f"Error predicting for ({lat}, {lon}): {e}")
            logger.exception("Full error:")
            return None

    def _construct_features(
        self,
        ndvi_recent: float,
        water_distance_km: float
    ) -> Dict[str, float]:
        """
        Construct feature dictionary for the model

        The model expects:
        - ndvi_t_minus_1: NDVI at previous time step
        - ndvi_delta: Change in NDVI
        - water_distance_km: Distance to water

        Since we only have current NDVI (ndvi_recent), we use fallback values:
        - ndvi_t_minus_1 = ndvi_recent (assume no change)
        - ndvi_delta = 0 (no historical data available)

        Args:
            ndvi_recent: Current NDVI value from grid
            water_distance_km: Distance to water from grid

        Returns:
            Feature dictionary
        """
        # Fallback: Use current NDVI as previous NDVI
        ndvi_t_minus_1 = ndvi_recent

        # Fallback: Set delta to 0 (no change)
        ndvi_delta = 0.0

        features = {
            'ndvi_t_minus_1': float(ndvi_t_minus_1),
            'ndvi_delta': float(ndvi_delta),
            'water_distance_km': float(water_distance_km)
        }

        return features

    def _build_feature_vector(self, features_dict: Dict[str, float]) -> np.ndarray:
        """
        Build feature vector in the order expected by the model

        Args:
            features_dict: Dictionary with feature values

        Returns:
            NumPy array with features in correct order
        """
        if model_manager.sklearn_features:
            # Use stored feature order from model
            feature_order = model_manager.sklearn_features
        else:
            # Default order
            feature_order = ['ndvi_t_minus_1', 'ndvi_delta', 'water_distance_km']

        # Build vector in correct order
        feature_vector = []
        for feature_name in feature_order:
            value = features_dict.get(feature_name, 0.0)
            feature_vector.append(value)

        return np.array(feature_vector)

    def predict_for_herds(
        self,
        herds: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Predict movement risk for detected herds

        Args:
            herds: List of herd dicts with 'lat', 'lng', 'id', 'count'

        Returns:
            List of herd predictions with risk scores
        """
        results = []

        for herd in herds:
            lat = herd.get('lat')
            lng = herd.get('lng')
            herd_id = herd.get('id', 'unknown')
            count = herd.get('count', 0)

            if lat is None or lng is None:
                continue

            # Predict for herd centroid
            prediction = self._predict_single(lat, lng)

            if prediction:
                prediction['herd_id'] = herd_id
                prediction['herd_count'] = count
                results.append(prediction)

        return results


# Global instance
movement_prediction_service = MovementPredictionService()


if __name__ == "__main__":
    # Test the service
    logging.basicConfig(level=logging.INFO)

    print("Testing Movement Prediction Service")
    print("=" * 60)

    # Mock detections
    test_detections = [
        {'lat': 13.1833, 'lon': 30.2167},
        {'lat': 13.2200, 'lon': 30.2500},
        {'lat': 13.1000, 'lon': 30.3000}
    ]

    print(f"\nTest detections: {len(test_detections)}")
    for i, det in enumerate(test_detections):
        print(f"  {i+1}. ({det['lat']}, {det['lon']})")

    # Try prediction (will fail if models not loaded)
    predictions = movement_prediction_service.predict_movement_risk(test_detections)

    if predictions:
        print(f"\n✓ Generated {len(predictions)} predictions")
        for pred in predictions:
            print(f"\n  Input: ({pred['input_lat']:.4f}, {pred['input_lon']:.4f})")
            print(f"  Matched cell: {pred['matched_cell_id']}")
            print(f"  Risk score: {pred['movement_risk_score']:.4f}")
    else:
        print("\n⚠ No predictions generated (models may not be loaded)")
