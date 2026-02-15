"""
Georeferencing utilities for converting pixel coordinates to lat/lng

Supports:
- GeoTIFF files with embedded geotransform
- Regular images with user-provided bounding box
- Satellite imagery from various sources
"""

import numpy as np
from typing import Tuple, Dict, Any, Optional
import logging

try:
    import rasterio
    from rasterio.transform import xy
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False
    logging.warning("rasterio not available. GeoTIFF support limited.")

logger = logging.getLogger(__name__)


class Georeferencer:
    """Convert pixel coordinates to geographic coordinates"""

    def __init__(self, image_path: Optional[str] = None, bounds: Optional[Dict] = None):
        """
        Initialize georeferencer

        Args:
            image_path: Path to GeoTIFF file (will extract geotransform)
            bounds: Manual bounds dict with {north, south, east, west} in decimal degrees
        """
        self.image_path = image_path
        self.bounds = bounds
        self.geotransform = None
        self.image_width = None
        self.image_height = None
        self.transform = None

        if image_path and RASTERIO_AVAILABLE:
            self._load_geotiff_metadata()
        elif bounds:
            self._setup_from_bounds()

    def _load_geotiff_metadata(self):
        """Load geotransform from GeoTIFF file"""
        try:
            with rasterio.open(self.image_path) as src:
                self.transform = src.transform
                self.image_width = src.width
                self.image_height = src.height
                self.bounds = {
                    'north': src.bounds.top,
                    'south': src.bounds.bottom,
                    'east': src.bounds.right,
                    'west': src.bounds.left
                }
                logger.info(f"Loaded GeoTIFF metadata: {self.image_width}x{self.image_height}")
                logger.info(f"Bounds: {self.bounds}")
        except Exception as e:
            logger.error(f"Could not load GeoTIFF metadata: {e}")
            raise

    def _setup_from_bounds(self):
        """Setup georeferencing from manual bounds"""
        if not self.bounds:
            raise ValueError("Bounds required for non-GeoTIFF images")

        logger.info(f"Using manual bounds: {self.bounds}")

    def pixel_to_latlon(
        self,
        pixel_x: float,
        pixel_y: float,
        image_width: Optional[int] = None,
        image_height: Optional[int] = None
    ) -> Tuple[float, float]:
        """
        Convert pixel coordinates to lat/lng

        Args:
            pixel_x: X coordinate in pixels (0 = left)
            pixel_y: Y coordinate in pixels (0 = top)
            image_width: Width of image in pixels (required if not GeoTIFF)
            image_height: Height of image in pixels (required if not GeoTIFF)

        Returns:
            (latitude, longitude) in decimal degrees
        """
        # Use GeoTIFF transform if available
        if self.transform is not None and RASTERIO_AVAILABLE:
            return self._pixel_to_latlon_geotiff(pixel_x, pixel_y)

        # Otherwise use bounds-based conversion
        if image_width is None or image_height is None:
            if self.image_width and self.image_height:
                image_width = self.image_width
                image_height = self.image_height
            else:
                raise ValueError("image_width and image_height required for non-GeoTIFF images")

        return self._pixel_to_latlon_bounds(pixel_x, pixel_y, image_width, image_height)

    def _pixel_to_latlon_geotiff(self, pixel_x: float, pixel_y: float) -> Tuple[float, float]:
        """Convert using GeoTIFF geotransform"""
        lng, lat = xy(self.transform, pixel_y, pixel_x)
        return float(lat), float(lng)

    def _pixel_to_latlon_bounds(
        self,
        pixel_x: float,
        pixel_y: float,
        image_width: int,
        image_height: int
    ) -> Tuple[float, float]:
        """
        Convert using manual bounds

        Simple affine transformation:
        - Map pixel X (0 to width) to longitude (west to east)
        - Map pixel Y (0 to height) to latitude (north to south)
        """
        if not self.bounds:
            raise ValueError("Bounds not set")

        # Normalize pixel coordinates to [0, 1]
        norm_x = pixel_x / image_width
        norm_y = pixel_y / image_height

        # Map to geographic coordinates
        lng = self.bounds['west'] + (norm_x * (self.bounds['east'] - self.bounds['west']))
        lat = self.bounds['north'] - (norm_y * (self.bounds['north'] - self.bounds['south']))

        return float(lat), float(lng)

    def batch_pixel_to_latlon(
        self,
        detections: list,
        image_width: Optional[int] = None,
        image_height: Optional[int] = None
    ) -> list:
        """
        Convert multiple detections from pixel to lat/lng

        Args:
            detections: List of dicts with 'x', 'y' pixel coordinates
            image_width: Image width in pixels
            image_height: Image height in pixels

        Returns:
            List of detections with added 'lat', 'lng' fields
        """
        georeferenced = []

        for det in detections:
            pixel_x = det.get('x', 0)
            pixel_y = det.get('y', 0)

            try:
                lat, lng = self.pixel_to_latlon(
                    pixel_x, pixel_y,
                    image_width, image_height
                )

                # Add lat/lng to detection
                det_geo = det.copy()
                det_geo['lat'] = lat
                det_geo['lng'] = lng
                georeferenced.append(det_geo)

            except Exception as e:
                logger.error(f"Error georeferencing detection at ({pixel_x}, {pixel_y}): {e}")
                # Skip this detection
                continue

        logger.info(f"Georeferenced {len(georeferenced)}/{len(detections)} detections")
        return georeferenced


def create_georeferencer_from_metadata(
    image_path: Optional[str] = None,
    metadata: Optional[Dict] = None
) -> Georeferencer:
    """
    Factory function to create georeferencer from various sources

    Args:
        image_path: Path to image (GeoTIFF or regular)
        metadata: Manual metadata with 'bounds' or 'corners'

    Returns:
        Configured Georeferencer
    """
    # Try GeoTIFF first
    if image_path and image_path.lower().endswith(('.tif', '.tiff')):
        try:
            return Georeferencer(image_path=image_path)
        except Exception as e:
            logger.warning(f"Could not load as GeoTIFF: {e}")

    # Try manual bounds
    if metadata and 'bounds' in metadata:
        return Georeferencer(bounds=metadata['bounds'])

    # Try corner points
    if metadata and 'corners' in metadata:
        corners = metadata['corners']
        bounds = {
            'north': max(corners['top_left'][0], corners['top_right'][0]),
            'south': min(corners['bottom_left'][0], corners['bottom_right'][0]),
            'west': min(corners['top_left'][1], corners['bottom_left'][1]),
            'east': max(corners['top_right'][1], corners['bottom_right'][1])
        }
        return Georeferencer(bounds=bounds)

    raise ValueError("Could not create georeferencer: provide image_path or metadata with bounds")


def estimate_bounds_from_location(
    center_lat: float,
    center_lng: float,
    width_km: float,
    height_km: float
) -> Dict[str, float]:
    """
    Estimate bounds from center point and dimensions

    Args:
        center_lat: Center latitude
        center_lng: Center longitude
        width_km: Width in kilometers
        height_km: Height in kilometers

    Returns:
        Bounds dict with {north, south, east, west}
    """
    # Rough conversion: 1 degree latitude ≈ 111 km
    # Longitude varies by latitude
    lat_offset = (height_km / 2) / 111
    lng_offset = (width_km / 2) / (111 * np.cos(np.radians(center_lat)))

    return {
        'north': center_lat + lat_offset,
        'south': center_lat - lat_offset,
        'east': center_lng + lng_offset,
        'west': center_lng - lng_offset
    }


def calculate_ground_distance(
    lat1: float,
    lng1: float,
    lat2: float,
    lng2: float
) -> float:
    """
    Calculate ground distance between two lat/lng points using Haversine formula

    Args:
        lat1, lng1: First point
        lat2, lng2: Second point

    Returns:
        Distance in meters
    """
    R = 6371000  # Earth radius in meters

    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    delta_phi = np.radians(lat2 - lat1)
    delta_lambda = np.radians(lng2 - lng1)

    a = (np.sin(delta_phi / 2) ** 2 +
         np.cos(phi1) * np.cos(phi2) * np.sin(delta_lambda / 2) ** 2)

    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    return R * c


# Example usage
if __name__ == "__main__":
    # Example 1: GeoTIFF
    print("Example 1: GeoTIFF with embedded geotransform")
    try:
        geo = Georeferencer(image_path="satellite.tif")
        lat, lng = geo.pixel_to_latlon(500, 500)
        print(f"Pixel (500, 500) -> Lat/Lng: ({lat}, {lng})")
    except Exception as e:
        print(f"Error: {e}")

    # Example 2: Manual bounds
    print("\nExample 2: Regular image with manual bounds")
    bounds = {
        'north': 13.30,
        'south': 13.10,
        'east': 30.40,
        'west': 30.20
    }
    geo = Georeferencer(bounds=bounds)
    lat, lng = geo.pixel_to_latlon(500, 500, image_width=1000, image_height=1000)
    print(f"Pixel (500, 500) -> Lat/Lng: ({lat}, {lng})")

    # Example 3: Batch conversion
    print("\nExample 3: Batch conversion of detections")
    detections = [
        {'x': 100, 'y': 100, 'confidence': 0.9},
        {'x': 500, 'y': 500, 'confidence': 0.85},
        {'x': 900, 'y': 900, 'confidence': 0.78}
    ]
    georeferenced = geo.batch_pixel_to_latlon(detections, image_width=1000, image_height=1000)
    for det in georeferenced:
        print(f"  ({det['x']}, {det['y']}) -> ({det['lat']:.4f}, {det['lng']:.4f})")
