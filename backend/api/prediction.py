from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, validator
from typing import List, Dict, Any
import logging

from models.model_manager import model_manager

logger = logging.getLogger(__name__)
router = APIRouter()

class PredictionRequest(BaseModel):
    herd_id: str
    detections: List[Dict[str, Any]]
    history: List[Dict[str, Any]] = []
    time_horizon_hours: int = 24

    @validator('detections')
    def validate_detections_have_coords(cls, v):
        """Ensure all detections have lat/lng coordinates"""
        if not v:
            raise ValueError("Detections list cannot be empty")

        for i, det in enumerate(v):
            if 'lat' not in det or 'lng' not in det:
                raise ValueError(
                    f"Detection {i} missing lat/lng coordinates. "
                    "Detections must be georeferenced before prediction."
                )

            # Validate lat/lng ranges
            lat, lng = det['lat'], det['lng']
            if not (-90 <= lat <= 90):
                raise ValueError(f"Invalid latitude {lat} at detection {i}")
            if not (-180 <= lng <= 180):
                raise ValueError(f"Invalid longitude {lng} at detection {i}")

        return v

    @validator('time_horizon_hours')
    def validate_time_horizon(cls, v):
        """Validate time horizon is reasonable"""
        if v not in [6, 12, 24, 48]:
            raise ValueError("time_horizon_hours must be one of: 6, 12, 24, 48")
        return v

class PredictionResponse(BaseModel):
    herd_id: str
    predictions: List[Dict[str, Any]]
    metadata: Dict[str, Any]

@router.post("/predict", response_model=PredictionResponse)
async def predict_movement(request: PredictionRequest):
    """
    Predict herd movement using LSTM

    Expects detections with lat/lng coordinates (georeferenced).
    Returns predicted future positions with confidence scores.

    Args:
        request: Prediction request with georeferenced herd detections

    Returns:
        Predicted future positions with timestamps and confidence
    """
    try:
        logger.info(f"Predicting movement for herd {request.herd_id}")
        logger.info(f"  - {len(request.detections)} detections")
        logger.info(f"  - Time horizon: {request.time_horizon_hours}h")

        # Validate we have lat/lng coordinates
        sample_det = request.detections[0]
        logger.info(f"  - Sample coords: ({sample_det['lat']:.4f}, {sample_det['lng']:.4f})")

        # Run LSTM prediction on lat/lng coordinates
        predictions = model_manager.predict_movement(
            request.detections,
            request.time_horizon_hours
        )

        logger.info(f"Generated {len(predictions)} prediction points")

        # Log sample prediction
        if len(predictions) > 1:
            pred_sample = predictions[1]  # Skip current position
            logger.info(
                f"  - Sample prediction at {pred_sample['time_offset_hours']}h: "
                f"({pred_sample['lat']:.4f}, {pred_sample['lng']:.4f}) "
                f"confidence={pred_sample['confidence']:.2f}"
            )

        return PredictionResponse(
            herd_id=request.herd_id,
            predictions=predictions,
            metadata={
                'num_detections': len(request.detections),
                'time_horizon_hours': request.time_horizon_hours,
                'prediction_points': len(predictions),
                'model_type': 'LSTM' if model_manager.lstm_model else 'mock'
            }
        )

    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error during prediction: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
