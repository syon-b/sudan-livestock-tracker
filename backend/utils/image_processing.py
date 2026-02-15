"""
Image preprocessing utilities for satellite imagery

Handles:
- GeoTIFF loading with metadata extraction
- RGB band extraction for YOLO
- Image normalization and resizing
- Tiling for large images
"""

import numpy as np
from PIL import Image
from typing import Tuple, Dict, Any, Optional, List
import logging

try:
    import rasterio
    from rasterio.enums import Resampling
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False
    logging.warning("rasterio not available. GeoTIFF support limited.")

logger = logging.getLogger(__name__)


class SatelliteImageProcessor:
    """Process satellite imagery for YOLO detection"""

    def __init__(self, image_path: str):
        self.image_path = image_path
        self.metadata = {}
        self.image_array = None
        self.is_geotiff = image_path.lower().endswith(('.tif', '.tiff'))

    def load_image(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Load image and extract metadata

        Returns:
            (image_array, metadata_dict)
            - image_array: RGB numpy array (H, W, 3)
            - metadata: Dict with bounds, transform, etc.
        """
        if self.is_geotiff and RASTERIO_AVAILABLE:
            return self._load_geotiff()
        else:
            return self._load_regular_image()

    def _load_geotiff(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Load GeoTIFF with georeferencing metadata"""
        logger.info(f"Loading GeoTIFF: {self.image_path}")

        with rasterio.open(self.image_path) as src:
            # Extract metadata
            self.metadata = {
                'width': src.width,
                'height': src.height,
                'crs': str(src.crs),
                'transform': src.transform,
                'bounds': {
                    'north': src.bounds.top,
                    'south': src.bounds.bottom,
                    'east': src.bounds.right,
                    'west': src.bounds.left
                },
                'count': src.count,
                'dtype': str(src.dtype)
            }

            # Read RGB bands
            # Sentinel-2: Band 4 (Red), Band 3 (Green), Band 2 (Blue)
            # Most GeoTIFFs: Band 1 (Red), Band 2 (Green), Band 3 (Blue)
            if src.count >= 3:
                # Read first 3 bands as RGB
                r = src.read(1)
                g = src.read(2)
                b = src.read(3)

                # Stack to RGB
                rgb = np.dstack([r, g, b])

                # Normalize to 0-255 if needed
                if rgb.dtype == np.uint16:
                    # Sentinel-2 is typically 0-10000 range
                    rgb = (rgb / rgb.max() * 255).astype(np.uint8)
                elif rgb.dtype == np.float32 or rgb.dtype == np.float64:
                    rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)

                self.image_array = rgb
                logger.info(f"Loaded GeoTIFF: {rgb.shape}, bounds: {self.metadata['bounds']}")

            else:
                raise ValueError(f"GeoTIFF must have at least 3 bands (RGB), has {src.count}")

        return self.image_array, self.metadata

    def _load_regular_image(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Load regular image (JPG, PNG)"""
        logger.info(f"Loading regular image: {self.image_path}")

        image = Image.open(self.image_path)

        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')

        self.image_array = np.array(image)

        # No georeferencing data, will need manual bounds
        self.metadata = {
            'width': image.width,
            'height': image.height,
            'mode': image.mode,
            'format': image.format,
            'bounds': None  # User must provide
        }

        logger.info(f"Loaded image: {self.image_array.shape}")

        return self.image_array, self.metadata

    def preprocess_for_yolo(
        self,
        target_size: Optional[Tuple[int, int]] = None,
        normalize: bool = True
    ) -> np.ndarray:
        """
        Preprocess image for YOLO detection

        Args:
            target_size: Optional (width, height) to resize to
            normalize: Normalize to 0-1 range

        Returns:
            Preprocessed image array
        """
        if self.image_array is None:
            self.load_image()

        processed = self.image_array.copy()

        # Resize if needed
        if target_size:
            image = Image.fromarray(processed)
            image = image.resize(target_size, Image.Resampling.LANCZOS)
            processed = np.array(image)
            logger.info(f"Resized to {target_size}")

        # Normalize
        if normalize and processed.dtype == np.uint8:
            processed = processed.astype(np.float32) / 255.0
            logger.info("Normalized to 0-1 range")

        return processed

    def tile_image(
        self,
        tile_size: int = 640,
        overlap: int = 100
    ) -> List[Tuple[np.ndarray, int, int]]:
        """
        Split large image into tiles for processing

        Args:
            tile_size: Size of each tile (YOLO typically uses 640x640)
            overlap: Overlap between tiles to avoid edge effects

        Returns:
            List of (tile_array, x_offset, y_offset)
        """
        if self.image_array is None:
            self.load_image()

        h, w = self.image_array.shape[:2]
        tiles = []
        stride = tile_size - overlap

        logger.info(f"Tiling {w}x{h} image with tile_size={tile_size}, overlap={overlap}")

        for y in range(0, h - tile_size + 1, stride):
            for x in range(0, w - tile_size + 1, stride):
                tile = self.image_array[y:y+tile_size, x:x+tile_size]
                tiles.append((tile, x, y))

        # Handle remaining edges
        # Right edge
        if w % stride != 0:
            x = w - tile_size
            for y in range(0, h - tile_size + 1, stride):
                tile = self.image_array[y:y+tile_size, x:x+tile_size]
                tiles.append((tile, x, y))

        # Bottom edge
        if h % stride != 0:
            y = h - tile_size
            for x in range(0, w - tile_size + 1, stride):
                tile = self.image_array[y:y+tile_size, x:x+tile_size]
                tiles.append((tile, x, y))

        # Bottom-right corner
        if w % stride != 0 and h % stride != 0:
            x, y = w - tile_size, h - tile_size
            tile = self.image_array[y:y+tile_size, x:x+tile_size]
            tiles.append((tile, x, y))

        logger.info(f"Created {len(tiles)} tiles")

        return tiles

    def get_bounds(self) -> Optional[Dict[str, float]]:
        """Get geographic bounds if available"""
        if self.metadata:
            return self.metadata.get('bounds')
        return None


def merge_tiled_detections(
    tile_detections: List[Tuple[List[Dict], int, int]],
    overlap: int = 100,
    iou_threshold: float = 0.5
) -> List[Dict]:
    """
    Merge detections from overlapping tiles, removing duplicates

    Args:
        tile_detections: List of (detections, x_offset, y_offset)
        overlap: Overlap used in tiling
        iou_threshold: IoU threshold for NMS

    Returns:
        Deduplicated list of detections
    """
    all_detections = []

    # Adjust coordinates to full image
    for detections, x_offset, y_offset in tile_detections:
        for det in detections:
            det_adjusted = det.copy()
            det_adjusted['x'] += x_offset
            det_adjusted['y'] += y_offset

            if 'bbox' in det_adjusted:
                det_adjusted['bbox'] = [
                    det_adjusted['bbox'][0] + x_offset,
                    det_adjusted['bbox'][1] + y_offset,
                    det_adjusted['bbox'][2] + x_offset,
                    det_adjusted['bbox'][3] + y_offset
                ]

            all_detections.append(det_adjusted)

    # Apply NMS (Non-Maximum Suppression) to remove duplicates
    if len(all_detections) > 0:
        all_detections = non_max_suppression(all_detections, iou_threshold)

    logger.info(f"Merged to {len(all_detections)} detections after NMS")

    return all_detections


def non_max_suppression(detections: List[Dict], iou_threshold: float = 0.5) -> List[Dict]:
    """
    Apply Non-Maximum Suppression to remove duplicate detections

    Args:
        detections: List of detections with bbox and confidence
        iou_threshold: IoU threshold for considering boxes as duplicates

    Returns:
        Filtered list of detections
    """
    if len(detections) == 0:
        return []

    # Sort by confidence
    detections = sorted(detections, key=lambda x: x.get('confidence', 0), reverse=True)

    keep = []
    skip = set()

    for i, det_a in enumerate(detections):
        if i in skip:
            continue

        keep.append(det_a)

        # Check against remaining detections
        for j, det_b in enumerate(detections[i+1:], start=i+1):
            if j in skip:
                continue

            # Calculate IoU
            if 'bbox' in det_a and 'bbox' in det_b:
                iou = calculate_iou(det_a['bbox'], det_b['bbox'])

                if iou > iou_threshold:
                    skip.add(j)  # Mark as duplicate

    return keep


def calculate_iou(box1: List[float], box2: List[float]) -> float:
    """
    Calculate Intersection over Union (IoU) between two bounding boxes

    Args:
        box1: [x1, y1, x2, y2]
        box2: [x1, y1, x2, y2]

    Returns:
        IoU value (0-1)
    """
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2

    # Intersection area
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)

    if x2_i < x1_i or y2_i < y1_i:
        return 0.0

    intersection = (x2_i - x1_i) * (y2_i - y1_i)

    # Union area
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection

    if union == 0:
        return 0.0

    return intersection / union


# Example usage
if __name__ == "__main__":
    # Example 1: Load GeoTIFF
    print("Example 1: Loading GeoTIFF")
    try:
        processor = SatelliteImageProcessor("satellite.tif")
        image, metadata = processor.load_image()
        print(f"Loaded: {image.shape}")
        print(f"Bounds: {metadata.get('bounds')}")
    except Exception as e:
        print(f"Error: {e}")

    # Example 2: Load regular image
    print("\nExample 2: Loading regular image")
    try:
        processor = SatelliteImageProcessor("photo.jpg")
        image, metadata = processor.load_image()
        print(f"Loaded: {image.shape}")
    except Exception as e:
        print(f"Error: {e}")

    # Example 3: Tile large image
    print("\nExample 3: Tiling")
    try:
        processor = SatelliteImageProcessor("large_image.jpg")
        processor.load_image()
        tiles = processor.tile_image(tile_size=640, overlap=100)
        print(f"Created {len(tiles)} tiles")
    except Exception as e:
        print(f"Error: {e}")
