from fastapi import APIRouter, UploadFile, File
from pydantic import BaseModel
from typing import Optional
import logging
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)
router = APIRouter()

class ImageryResponse(BaseModel):
    imagery_id: str
    path: str
    source: str

@router.get("/imagery/sentinel2")
async def get_sentinel2_imagery(
    north: float,
    south: float,
    east: float,
    west: float,
    date_start: str,
    date_end: str
):
    """
    Fetch Sentinel-2 imagery for bounding box

    Note: This is a placeholder. Full implementation requires Sentinel Hub API.
    """
    logger.info(f"Sentinel-2 request: bbox=[{north},{south},{east},{west}], dates=[{date_start},{date_end}]")

    # For now, return mock response
    # TODO: Implement actual Sentinel Hub API integration
    return {
        "status": "mock",
        "message": "Sentinel-2 integration not yet implemented. Use custom image upload.",
        "bounds": {
            "north": north,
            "south": south,
            "east": east,
            "west": west
        }
    }

@router.post("/imagery/upload", response_model=ImageryResponse)
async def upload_custom_imagery(file: UploadFile = File(...)):
    """
    Upload custom imagery (GeoTIFF, JPG, PNG)

    Args:
        file: Uploaded imagery file

    Returns:
        Imagery ID and path for later detection
    """
    try:
        logger.info(f"Uploading custom imagery: {file.filename}")

        # Save file
        upload_dir = Path("backend/data/uploads")
        upload_dir.mkdir(parents=True, exist_ok=True)

        file_path = upload_dir / file.filename

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        logger.info(f"Saved imagery to {file_path}")

        return ImageryResponse(
            imagery_id=file.filename,
            path=str(file_path),
            source="custom_upload"
        )

    except Exception as e:
        logger.error(f"Error uploading imagery: {e}")
        raise
