from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import numpy as np
from pathlib import Path
import tempfile
import logging

from models.model_manager import model_manager
from services.clustering_service import cluster_cows_into_herds
from utils.image_processing import SatelliteImageProcessor
from utils.geo_utils import Georeferencer, create_georeferencer_from_metadata

logger = logging.getLogger(__name__)
router = APIRouter()

class DetectionResponse(BaseModel):
    individual_cows: List[Dict[str, Any]]
    herds: List[Dict[str, Any]]
    total_count: int
    metadata: Dict[str, Any]

@router.post("/detect", response_model=DetectionResponse)
async def detect_cows(
    file: Optional[UploadFile] = File(None),
    imagery_id: Optional[str] = Form(None),
    conf_threshold: float = Form(0.5),
    bounds_north: Optional[float] = Form(None),
    bounds_south: Optional[float] = Form(None),
    bounds_east: Optional[float] = Form(None),
    bounds_west: Optional[float] = Form(None)
):
    """
    Detect cows in uploaded imagery using YOLO and convert to lat/lng

    Args:
        file: Uploaded image file (GeoTIFF or regular image)
        imagery_id: ID of previously uploaded imagery
        conf_threshold: Confidence threshold for detections
        bounds_north/south/east/west: Manual geographic bounds if not GeoTIFF

    Returns:
        Individual cow detections with lat/lng and clustered herds
    """
    try:
        image_path = None
        temp_file = None

        # Load image
        if file:
            logger.info(f"Processing uploaded file: {file.filename}")

            # Save to temporary file
            suffix = Path(file.filename).suffix
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            contents = await file.read()
            temp_file.write(contents)
            temp_file.close()
            image_path = temp_file.name

        elif imagery_id:
            logger.info(f"Processing imagery ID: {imagery_id}")
            image_path = f"backend/data/uploads/{imagery_id}"

            if not Path(image_path).exists():
                raise HTTPException(status_code=404, detail=f"Imagery {imagery_id} not found")
        else:
            # Use mock data
            logger.info("No image provided, using mock data")
            return generate_mock_detection_response()

        # Process satellite imagery
        processor = SatelliteImageProcessor(image_path)
        image_array, metadata = processor.load_image()

        logger.info(f"Loaded image: {image_array.shape}, metadata: {metadata}")

        # Run YOLO detection (pixel coordinates)
        detections = model_manager.detect_cows(image_array, conf_threshold)

        logger.info(f"YOLO detected {len(detections)} cows in pixel coordinates")

        # Convert pixel coordinates to lat/lng
        if metadata.get('bounds'):
            # GeoTIFF with embedded bounds
            logger.info("Using GeoTIFF bounds for georeferencing")
            georeferencer = Georeferencer(image_path=image_path)
        elif all([bounds_north, bounds_south, bounds_east, bounds_west]):
            # Manual bounds provided
            logger.info("Using manual bounds for georeferencing")
            bounds = {
                'north': bounds_north,
                'south': bounds_south,
                'east': bounds_east,
                'west': bounds_west
            }
            georeferencer = Georeferencer(bounds=bounds)
        else:
            # Default to Sudan region
            logger.warning("No bounds provided, using default Sudan region")
            bounds = {
                'north': 13.30,
                'south': 13.10,
                'east': 30.40,
                'west': 30.20
            }
            georeferencer = Georeferencer(bounds=bounds)

        # Batch convert all detections to lat/lng
        detections_geo = georeferencer.batch_pixel_to_latlon(
            detections,
            image_width=metadata['width'],
            image_height=metadata['height']
        )

        logger.info(f"Georeferenced {len(detections_geo)} detections to lat/lng")

        # Cluster into herds using lat/lng coordinates
        herds = cluster_cows_into_herds(detections_geo)

        logger.info(f"Detection complete: {len(detections_geo)} cows in {len(herds)} herds")

        # Clean up temp file
        if temp_file:
            try:
                Path(temp_file.name).unlink()
            except:
                pass

        return DetectionResponse(
            individual_cows=detections_geo,
            herds=herds,
            total_count=len(detections_geo),
            metadata={
                'image_size': {'width': metadata['width'], 'height': metadata['height']},
                'bounds': georeferencer.bounds,
                'is_geotiff': metadata.get('crs') is not None
            }
        )

    except Exception as e:
        logger.error(f"Error during detection: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(e)}")


def generate_mock_detection_response() -> DetectionResponse:
    """Generate mock response for testing"""
    logger.info("Generating mock detection response")

    # Mock detections with lat/lng
    cows = []
    herds = []

    herd_centers = [
        {'lat': 13.15, 'lng': 30.18},
        {'lat': 13.22, 'lng': 30.25},
        {'lat': 13.10, 'lng': 30.30}
    ]

    for idx, center in enumerate(herd_centers):
        cows_in_herd = []
        count = np.random.randint(20, 40)

        for i in range(count):
            cow = {
                'x': float(500 + np.random.randint(-200, 200)),
                'y': float(500 + np.random.randint(-200, 200)),
                'lat': center['lat'] + (np.random.random() - 0.5) * 0.01,
                'lng': center['lng'] + (np.random.random() - 0.5) * 0.01,
                'confidence': float(0.7 + np.random.random() * 0.25),
                'bbox': [0, 0, 50, 50]
            }
            cows.append(cow)
            cows_in_herd.append(cow)

        herds.append({
            'id': f'H-{str(idx + 1).zfill(3)}',
            'lat': center['lat'],
            'lng': center['lng'],
            'count': count,
            'confidence': 0.85,
            'detections': cows_in_herd
        })

    return DetectionResponse(
        individual_cows=cows,
        herds=herds,
        total_count=len(cows),
        metadata={
            'image_size': {'width': 1000, 'height': 1000},
            'bounds': {'north': 13.30, 'south': 13.10, 'east': 30.40, 'west': 30.20},
            'is_geotiff': False,
            'mock': True
        }
    )
