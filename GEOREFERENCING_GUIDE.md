# Georeferencing Guide

This guide explains how the Sudan Livestock Tracker converts YOLO pixel coordinates to actual latitude/longitude coordinates for feeding into the LSTM prediction model.

## The Complete Pipeline

```
┌─────────────────┐
│ Satellite Image │
│  (GeoTIFF/JPG)  │
└────────┬────────┘
         │
         ▼
┌─────────────────────┐
│  YOLO Detection     │
│  Input: RGB image   │
│  Output: Pixel coords│
│  Example: (x=500,   │
│            y=750)    │
└────────┬────────────┘
         │
         ▼
┌──────────────────────────┐
│  Georeferencing          │
│  Input: Pixel coords +   │
│         Image metadata   │
│  Output: Lat/Lng coords  │
│  Example: (13.1833°N,    │
│            30.2167°E)    │
└────────┬─────────────────┘
         │
         ▼
┌────────────────────────┐
│  LSTM Prediction       │
│  Input: Lat/Lng coords │
│  Output: Future        │
│          positions     │
└────────────────────────┘
```

## Methods for Georeferencing

### Method 1: GeoTIFF (Automatic)

**Best for:** Satellite imagery from Sentinel-2, Landsat, drones with GPS

GeoTIFF files have embedded georeference information (geotransform matrix) that maps pixel coordinates to geographic coordinates.

```python
from utils.image_processing import SatelliteImageProcessor
from utils.geo_utils import Georeferencer

# Load GeoTIFF
processor = SatelliteImageProcessor("satellite.tif")
image, metadata = processor.load_image()

# Metadata automatically extracted:
# {
#   'bounds': {'north': 13.30, 'south': 13.10, 'east': 30.40, 'west': 30.20},
#   'transform': Affine(0.0001, 0, 30.20, 0, -0.0001, 13.30),
#   'crs': 'EPSG:4326'
# }

# Create georeferencer (reads embedded metadata)
georeferencer = Georeferencer(image_path="satellite.tif")

# Convert pixel to lat/lng
lat, lng = georeferencer.pixel_to_latlon(pixel_x=500, pixel_y=750)
# Output: (13.1833, 30.2167)
```

**How it works:**
- GeoTIFF stores an affine transformation matrix
- Maps pixel row/col to geographic coordinates
- Accounts for rotation, scale, and projection

### Method 2: Manual Bounds

**Best for:** Regular images (JPG, PNG) where you know the geographic extent

If you have a non-GeoTIFF image but know its geographic coverage, provide manual bounds.

```python
from utils.geo_utils import Georeferencer

# Define geographic bounds
bounds = {
    'north': 13.30,  # Northernmost latitude
    'south': 13.10,  # Southernmost latitude
    'east': 30.40,   # Easternmost longitude
    'west': 30.20    # Westernmost longitude
}

# Create georeferencer with manual bounds
georeferencer = Georeferencer(bounds=bounds)

# Convert pixel to lat/lng (need image dimensions)
lat, lng = georeferencer.pixel_to_latlon(
    pixel_x=500,
    pixel_y=750,
    image_width=1000,
    image_height=1000
)
```

**How it works:**
- Assumes image is aligned to lat/lng grid (no rotation)
- Linearly interpolates between bounds
- Formula:
  ```
  lng = west + (pixel_x / width) * (east - west)
  lat = north - (pixel_y / height) * (north - south)
  ```

### Method 3: Corner Points

**Best for:** Images where you know the coordinates of specific corners

```python
from utils.geo_utils import create_georeferencer_from_metadata

metadata = {
    'corners': {
        'top_left': (13.30, 30.20),      # (lat, lng)
        'top_right': (13.30, 30.40),
        'bottom_left': (13.10, 30.20),
        'bottom_right': (13.10, 30.40)
    }
}

georeferencer = create_georeferencer_from_metadata(metadata=metadata)
```

## Using the Detection API

### With GeoTIFF (Automatic)

```bash
curl -X POST http://localhost:8000/api/detect \
  -F "file=@satellite.tif" \
  -F "conf_threshold=0.5"
```

Response:
```json
{
  "individual_cows": [
    {
      "x": 500,
      "y": 750,
      "lat": 13.1833,
      "lng": 30.2167,
      "confidence": 0.92
    }
  ],
  "metadata": {
    "is_geotiff": true,
    "bounds": {"north": 13.30, "south": 13.10, "east": 30.40, "west": 30.20}
  }
}
```

### With Manual Bounds

```bash
curl -X POST http://localhost:8000/api/detect \
  -F "file=@drone_photo.jpg" \
  -F "conf_threshold=0.5" \
  -F "bounds_north=13.30" \
  -F "bounds_south=13.10" \
  -F "bounds_east=30.40" \
  -F "bounds_west=30.20"
```

## Frontend Usage

### With GeoTIFF

1. Go to **Settings** tab
2. Under "Custom Imagery Source", select your GeoTIFF file
3. Click **Detect Cows** button
4. System automatically extracts bounds

### With Regular Image

1. Go to **Settings** tab
2. Fill in **Manual Bounds**:
   - North: 13.30
   - South: 13.10
   - East: 30.40
   - West: 30.20
3. Select your image file
4. Click **Detect Cows** button

## Complete Example Pipeline

```python
from backend.detect_and_predict import main

# Run complete pipeline
python backend/detect_and_predict.py \
  --image satellite.tif \
  --conf 0.5 \
  --horizon 24 \
  --output results.json
```

This will:
1. Load image and extract metadata
2. Run YOLO detection → pixel coordinates
3. Georeference → lat/lng coordinates
4. Cluster into herds
5. Predict movements → future lat/lng positions

## Validation

The prediction endpoint validates that all detections have proper lat/lng coordinates:

```python
# This will FAIL:
{
  "herd_id": "H-001",
  "detections": [
    {"x": 500, "y": 750, "confidence": 0.9}  # Missing lat/lng
  ]
}

# This will SUCCEED:
{
  "herd_id": "H-001",
  "detections": [
    {"lat": 13.1833, "lng": 30.2167, "confidence": 0.9}  # Has lat/lng
  ]
}
```

## How to Get Bounds for Your Images

### Option 1: Use GPS Data

If your drone or camera has GPS, check image EXIF data:

```bash
exiftool photo.jpg | grep GPS
```

### Option 2: Use Google Maps

1. Open Google Maps
2. Right-click on image corners
3. Note lat/lng coordinates
4. North = highest latitude
5. South = lowest latitude
6. East = highest longitude
7. West = lowest longitude

### Option 3: Use Existing GIS Data

If you have a shapefile or KML of the area:
```python
import geopandas as gpd

gdf = gpd.read_file("area.shp")
bounds = gdf.total_bounds  # [west, south, east, north]
```

## Accuracy Considerations

### GeoTIFF
- **Accuracy**: Very high (depends on satellite resolution)
- **Resolution**: Sentinel-2 = 10m, Landsat = 15m
- **Best for**: Large-area monitoring

### Manual Bounds
- **Accuracy**: Depends on how accurately you know bounds
- **Error**: ±0.001° = ±111m at equator
- **Best for**: Small areas with known coverage

### Tips for Best Results

1. **Use GeoTIFF when possible** - automatic and accurate
2. **For drones**: Enable GPS tagging in camera settings
3. **Verify bounds**: Check if detected positions make sense on map
4. **Resolution matters**: Higher resolution = better detection
5. **Cloud coverage**: Avoid areas with clouds (affects detection)

## Troubleshooting

### "Detection missing lat/lng coordinates"
**Cause:** Georeferencing failed
**Fix:** Provide manual bounds or use GeoTIFF

### "Invalid latitude/longitude"
**Cause:** Bounds outside valid range (-90 to 90 lat, -180 to 180 lng)
**Fix:** Double-check your bounds values

### "Detections appear in wrong location on map"
**Cause:** Incorrect bounds or coordinate system mismatch
**Fix:** Verify bounds using Google Maps, ensure using decimal degrees (not DMS)

### "No detections found"
**Cause:** Image resolution too low or cows not visible
**Fix:** Use higher resolution imagery (< 10m/pixel recommended)

## References

- **GeoTIFF Specification**: https://gdal.org/drivers/raster/gtiff.html
- **Sentinel-2 Data**: https://scihub.copernicus.eu/
- **rasterio Documentation**: https://rasterio.readthedocs.io/
- **Coordinate Systems**: https://epsg.io/4326 (WGS84)
