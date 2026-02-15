"""
Movement risk prediction API endpoints

Accepts cattle detections from YOLO and predicts movement risk using sklearn model.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, validator
from typing import List, Dict, Any
import logging

from models.model_manager import model_manager
from services.movement_prediction_service import movement_prediction_service
from utils.grid_features_loader import grid_features_loader

logger = logging.getLogger(__name__)
router = APIRouter()


class DetectionInput(BaseModel):
    """Single cattle detection from YOLO"""
    lat: float
    lon: float

    @validator('lat')
    def validate_latitude(cls, v):
        if not -90 <= v <= 90:
            raise ValueError(f"Invalid latitude: {v}")
        return v

    @validator('lon')
    def validate_longitude(cls, v):
        if not -180 <= v <= 180:
            raise ValueError(f"Invalid longitude: {v}")
        return v


class MovementRiskRequest(BaseModel):
    """Request for movement risk prediction"""
    detections: List[DetectionInput]

    @validator('detections')
    def validate_detections(cls, v):
        if len(v) == 0:
            raise ValueError("Detections list cannot be empty")
        if len(v) > 10000:
            raise ValueError("Too many detections (max 10000)")
        return v


class MovementRiskResponse(BaseModel):
    """Response with movement risk predictions"""
    predictions: List[Dict[str, Any]]
    total_detections: int
    successful_predictions: int
    grid_statistics: Dict[str, Any]


@router.post("/movement-risk", response_model=MovementRiskResponse)
async def predict_movement_risk(request: MovementRiskRequest):
    """
    Predict cattle movement risk based on YOLO detections

    **Pipeline:**
    1. Accept YOLO detections (lat/lon coordinates)
    2. For each detection, find nearest grid cell using KDTree
    3. Extract grid features (NDVI, water distance)
    4. Construct model feature vector
    5. Apply imputer
    6. Predict movement risk using trained sklearn model
    7. Return risk scores

    **IMPORTANT:**
    - Lat/lon coordinates are ONLY used for grid lookup
    - They are NOT passed directly to the sklearn model
    - Model uses grid features (NDVI, water distance, etc.)

    Args:
        request: List of cattle detections with lat/lon

    Returns:
        Movement risk predictions for each detection

    Example request:
    ```json
    {
      "detections": [
        {"lat": 13.1833, "lon": 30.2167},
        {"lat": 13.2200, "lon": 30.2500}
      ]
    }
    ```

    Example response:
    ```json
    {
      "predictions": [
        {
          "input_lat": 13.1833,
          "input_lon": 30.2167,
          "matched_cell_id": 1234,
          "movement_risk_score": 0.72,
          "features_used": {
            "ndvi_t_minus_1": 0.45,
            "ndvi_delta": 0.0,
            "water_distance_km": 2.5
          }
        }
      ],
      "total_detections": 2,
      "successful_predictions": 2
    }
    ```
    """
    try:
        # Check if sklearn model is loaded
        if not model_manager.sklearn_model:
            raise HTTPException(
                status_code=503,
                detail="Sklearn movement model not loaded. Please configure SKLEARN_MODEL_PATH in .env"
            )

        # Check if grid features are loaded
        if not grid_features_loader.is_loaded:
            raise HTTPException(
                status_code=503,
                detail="Grid features not loaded. Please ensure grid_features.csv exists"
            )

        logger.info(f"Received movement risk request for {len(request.detections)} detections")

        # Convert to dict format
        detections_list = [
            {'lat': det.lat, 'lon': det.lon}
            for det in request.detections
        ]

        # Run prediction service
        predictions = movement_prediction_service.predict_movement_risk(
            detections=detections_list,
            use_grid_lookup=True
        )

        logger.info(f"Generated {len(predictions)}/{len(detections_list)} predictions")

        # Get grid statistics
        grid_stats = grid_features_loader.get_statistics()

        return MovementRiskResponse(
            predictions=predictions,
            total_detections=len(detections_list),
            successful_predictions=len(predictions),
            grid_statistics=grid_stats
        )

    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error in movement risk prediction: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@router.post("/movement-risk/herds")
async def predict_herd_movement_risk(herds: List[Dict[str, Any]]):
    """
    Predict movement risk for detected herds

    Accepts herd data (from clustering) and predicts risk for each herd centroid.

    Args:
        herds: List of herd dicts with 'id', 'lat', 'lng', 'count'

    Returns:
        Movement risk predictions for each herd
    """
    try:
        if not model_manager.sklearn_model:
            raise HTTPException(
                status_code=503,
                detail="Sklearn movement model not loaded"
            )

        if not grid_features_loader.is_loaded:
            raise HTTPException(
                status_code=503,
                detail="Grid features not loaded"
            )

        logger.info(f"Received herd movement risk request for {len(herds)} herds")

        predictions = movement_prediction_service.predict_for_herds(herds)

        logger.info(f"Generated {len(predictions)} herd risk predictions")

        return {
            'predictions': predictions,
            'total_herds': len(herds),
            'successful_predictions': len(predictions)
        }

    except Exception as e:
        logger.error(f"Error in herd risk prediction: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/movement-risk/grid-info")
async def get_grid_info():
    """
    Get information about the loaded grid features

    Returns statistics about the grid including:
    - Total number of cells
    - Lat/lon ranges
    - NDVI statistics
    - Water distance statistics
    """
    try:
        if not grid_features_loader.is_loaded:
            raise HTTPException(
                status_code=503,
                detail="Grid features not loaded"
            )

        stats = grid_features_loader.get_statistics()

        return {
            'grid_loaded': True,
            'statistics': stats
        }

    except Exception as e:
        logger.error(f"Error getting grid info: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/movement-risk/test")
async def test_movement_risk():
    """
    Test endpoint to verify movement risk prediction is working

    Returns a sample prediction for a test coordinate.
    """
    try:
        # Check system status
        status = {
            'sklearn_model_loaded': model_manager.sklearn_model is not None,
            'grid_features_loaded': grid_features_loader.is_loaded,
            'ready': False
        }

        if not status['sklearn_model_loaded']:
            status['message'] = "Sklearn model not loaded"
            return status

        if not status['grid_features_loaded']:
            status['message'] = "Grid features not loaded"
            return status

        # Run test prediction
        test_detection = {'lat': 13.1833, 'lon': 30.2167}

        logger.info("Running test prediction...")
        prediction = movement_prediction_service._predict_single(
            lat=test_detection['lat'],
            lon=test_detection['lon']
        )

        if prediction:
            status['ready'] = True
            status['message'] = "Movement risk prediction system operational"
            status['test_prediction'] = prediction
        else:
            status['message'] = "Prediction failed for test coordinate"

        return status

    except Exception as e:
        logger.error(f"Test failed: {e}", exc_info=True)
        return {
            'ready': False,
            'message': f"Test failed: {str(e)}"
        }
