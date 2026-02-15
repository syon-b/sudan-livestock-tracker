# Cattle Detection Model Integration

## ✅ Model Successfully Integrated!

Your trained YOLOv8 cattle detection model is now integrated and working.

### Model Details

**Location:** `/Users/syonbhushan/Downloads/TKS-UN/cow_geolocation_ai/runs/detect/runs/train/cow_detector_cpu/weights/best.pt`

**Model Specifications:**
- **Architecture:** YOLOv8n (Nano - optimized for CPU)
- **Task:** Object Detection
- **Classes:** 1 class - `cow`
- **Size:** 6.0 MB
- **Format:** PyTorch (.pt)
- **Training:** CPU-optimized

**Model Architecture:**
```
YOLOv8n
├── Backbone: CSPDarknet53 (depth_multiple: 0.33, width_multiple: 0.25)
├── Neck: PANet with C2f blocks
└── Head: Detection head for single class (cow)
```

### Test Results

```
✓ Model loaded successfully
✓ Detection test passed
✓ Found 2 detections in test image
✓ Class names: {0: 'cow'}
```

**Sample Detection Output:**
```python
{
  'x': 298.64,           # Center X coordinate (pixels)
  'y': 30.96,            # Center Y coordinate (pixels)
  'bbox': [215.15, 0.0, 382.14, 61.91],  # Bounding box [x1, y1, x2, y2]
  'confidence': 0.499     # Detection confidence (0-1)
}
```

## How to Use

### Method 1: Start the Backend API

```bash
cd backend
python app.py
```

The model will automatically load on startup:
```
Loading YOLOv8 detector from /Users/syonbhushan/Downloads/TKS-UN/.../best.pt
✓ YOLOv8 model loaded successfully
  Model type: YOLO
  Model file: best.pt
  Task: detect
```

### Method 2: Use the Detection API

**Upload an image for detection:**
```bash
curl -X POST http://localhost:8000/api/detect \
  -F "file=@my_cattle_image.jpg" \
  -F "conf_threshold=0.5" \
  -F "bounds_north=13.30" \
  -F "bounds_south=13.10" \
  -F "bounds_east=30.40" \
  -F "bounds_west=30.20"
```

**Response:**
```json
{
  "individual_cows": [
    {
      "x": 500.2,
      "y": 750.8,
      "lat": 13.1833,
      "lng": 30.2167,
      "confidence": 0.87,
      "bbox": [450, 700, 550, 800]
    }
  ],
  "herds": [
    {
      "id": "H-001",
      "lat": 13.1850,
      "lng": 30.2180,
      "count": 23,
      "confidence": 0.85
    }
  ],
  "total_count": 23
}
```

### Method 3: Use the Frontend

1. Start backend: `cd backend && python app.py`
2. Start frontend: `python -m http.server 3000`
3. Open http://localhost:3000/cow-tracker.html
4. Go to **Settings** → **Custom Imagery Source**
5. Upload your cattle image
6. Click **"Detect Cows"**

### Method 4: Use the Pipeline Script

```bash
cd backend

# Run complete detection and prediction pipeline
python detect_and_predict.py \
  --image /path/to/cattle_image.jpg \
  --bounds 13.30,13.10,30.40,30.20 \
  --conf 0.5 \
  --horizon 24 \
  --output results.json
```

## Configuration

The model path is configured in `.env`:

```bash
# YOLO Model Path
YOLO_MODEL_PATH=/Users/syonbhushan/Downloads/TKS-UN/cow_geolocation_ai/runs/detect/runs/train/cow_detector_cpu/weights/best.pt
```

You can also use the symlink for easier access:
```bash
YOLO_MODEL_PATH=backend/models/cow_detector.pt
```

## Performance Tips

### 1. Confidence Threshold

Adjust based on your needs:
- **High precision** (fewer false positives): `conf=0.7` or higher
- **High recall** (catch more cows): `conf=0.3` to `0.5`
- **Balanced** (recommended): `conf=0.5`

```python
detections = model_manager.detect_cows(image, conf_threshold=0.5)
```

### 2. Image Size

Your model was trained on a specific input size (likely 640x640). For best results:
- Resize large images to 640x640 before detection
- Or use the tiling feature for very large satellite images

### 3. CPU vs GPU

Your model is optimized for CPU. To use GPU if available:
```python
from ultralytics import YOLO

model = YOLO('best.pt')
model.to('cuda')  # Move to GPU if available
```

### 4. Batch Processing

For multiple images:
```python
from models.model_manager import model_manager
from utils.image_processing import SatelliteImageProcessor

images = ['img1.jpg', 'img2.jpg', 'img3.jpg']

for img_path in images:
    processor = SatelliteImageProcessor(img_path)
    image, metadata = processor.load_image()

    detections = model_manager.detect_cows(image, conf_threshold=0.5)
    print(f"{img_path}: {len(detections)} cows detected")
```

## Troubleshooting

### Model Not Found
```
WARNING: YOLO model not found at [...]. Using mock mode.
```

**Fix:**
1. Check the path in `.env` file
2. Verify the file exists: `ls -lh /Users/syonbhushan/Downloads/TKS-UN/.../best.pt`
3. Check permissions: `chmod +r best.pt`

### Low Detection Accuracy

**Possible causes:**
1. **Image quality too low**: Use higher resolution images
2. **Lighting conditions**: Model may be trained on specific lighting
3. **Distance/scale mismatch**: Cows appear too small or too large
4. **Occlusion**: Cows hidden by vegetation or terrain

**Solutions:**
- Lower confidence threshold: `conf=0.3`
- Use images similar to training data
- Crop/zoom to appropriate scale
- Consider retraining with more diverse data

### Memory Issues

If running out of memory on large images:

```python
from utils.image_processing import SatelliteImageProcessor

processor = SatelliteImageProcessor('large_image.tif')
processor.load_image()

# Tile the image
tiles = processor.tile_image(tile_size=640, overlap=100)

# Process each tile
all_detections = []
for tile, x_offset, y_offset in tiles:
    dets = model_manager.detect_cows(tile)
    # Adjust coordinates
    for det in dets:
        det['x'] += x_offset
        det['y'] += y_offset
    all_detections.extend(dets)
```

## Model Information

Run the test script to see detailed model information:
```bash
cd backend
python test_model.py
```

Output:
```
================================================================================
COW DETECTION MODEL TEST
================================================================================

Attempting to load YOLO model from:
  /Users/syonbhushan/Downloads/TKS-UN/.../best.pt

✓ Model loaded successfully!
  Model type: YOLO
  Model file: best.pt
  Task: detect

✓ Detection completed!
  Found 2 detections

================================================================================
MODEL INFORMATION
================================================================================
Class names: {0: 'cow'}
Model config: YOLOv8n architecture details...

✓ All tests passed!
```

## Next Steps

### 1. Test with Real Images

Upload some actual cattle images to test detection accuracy:
```bash
curl -X POST http://localhost:8000/api/detect \
  -F "file=@real_cattle_photo.jpg" \
  -F "conf_threshold=0.5"
```

### 2. Adjust Confidence Threshold

Experiment to find the optimal threshold for your use case:
- Try: 0.3, 0.5, 0.7, 0.9
- Compare false positives vs missed detections

### 3. Add LSTM Predictor

Train or obtain an LSTM model for movement prediction and place it at:
```
backend/models/movement_predictor_lstm.pkl
```

### 4. Production Deployment

For production use:
- Use GPU for faster inference
- Implement caching for processed images
- Set up monitoring for detection accuracy
- Configure alerts for low confidence detections

## Support

If you encounter issues:
1. Check backend logs: Look for error messages when loading the model
2. Run test script: `python backend/test_model.py`
3. Verify file paths in `.env`
4. Check Python environment has all dependencies: `pip install -r backend/requirements.txt`

---

**Model Status:** ✅ **ACTIVE AND WORKING**

Your cattle detection model is successfully integrated and ready to use!
