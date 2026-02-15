# Quick Start Guide

Get started with your cattle detection system in 3 minutes!

## ✅ Prerequisites

Your YOLOv8 cattle detection model is **already configured** at:
```
/Users/syonbhushan/Downloads/TKS-UN/cow_geolocation_ai/runs/detect/runs/train/cow_detector_cpu/weights/best.pt
```

## Step 1: Install Dependencies (First Time Only)

```bash
cd /Users/syonbhushan/Downloads/TKS-P/backend
pip install -r requirements.txt
```

This takes about 2-3 minutes.

## Step 2: Test Your Model

```bash
cd /Users/syonbhushan/Downloads/TKS-P/backend
python test_model.py
```

**Expected output:**
```
✓ YOLOv8 model loaded successfully
  Model type: YOLO
  Model file: best.pt
  Task: detect

✓ Detection completed!
  Found detections

Class names: {0: 'cow'}

✓ All tests passed!
```

## Step 3: Start the System

### Option A: Full System (Recommended)

**Terminal 1 - Backend:**
```bash
cd /Users/syonbhushan/Downloads/TKS-P/backend
python app.py
```

Wait for: `✓ YOLOv8 model loaded successfully`

**Terminal 2 - Frontend:**
```bash
cd /Users/syonbhushan/Downloads/TKS-P
python -m http.server 3000
```

**Open browser:** http://localhost:3000/cow-tracker.html

### Option B: API Only (Testing)

```bash
cd /Users/syonbhushan/Downloads/TKS-P/backend
python app.py
```

Test endpoint:
```bash
curl http://localhost:8000/health
```

## Step 4: Detect Cattle

### Method 1: Via Web Interface

1. Go to http://localhost:3000/cow-tracker.html
2. Click **Settings** tab
3. Under "Custom Imagery Source", click **Choose File**
4. Select a photo with cattle
5. *Optional:* Fill in "Manual Bounds" if you know the GPS coordinates
6. Go back to **Map** tab
7. Click **"Detect Cows"** button
8. Watch the magic happen! 🐄

### Method 2: Via API (cURL)

```bash
# Replace with path to your cattle image
curl -X POST http://localhost:8000/api/detect \
  -F "file=@/path/to/cattle_photo.jpg" \
  -F "conf_threshold=0.5" \
  | jq '.'
```

**Sample output:**
```json
{
  "individual_cows": [
    {
      "x": 450.2,
      "y": 320.5,
      "lat": 13.1850,
      "lng": 30.2180,
      "confidence": 0.87,
      "bbox": [400, 280, 500, 360]
    }
  ],
  "herds": [
    {
      "id": "H-001",
      "lat": 13.1855,
      "lng": 30.2185,
      "count": 15,
      "confidence": 0.85
    }
  ],
  "total_count": 15,
  "metadata": {
    "image_size": {"width": 1920, "height": 1080},
    "is_geotiff": false
  }
}
```

### Method 3: Via Python Script

```bash
cd /Users/syonbhushan/Downloads/TKS-P/backend

python detect_and_predict.py \
  --image /path/to/cattle_photo.jpg \
  --bounds 13.30,13.10,30.40,30.20 \
  --conf 0.5 \
  --horizon 24 \
  --output results.json
```

**Output:**
```
[1/6] Loading models...
✓ YOLOv8 model loaded successfully

[2/6] Loading satellite image: cattle_photo.jpg
  Image size: 1920 x 1080

[3/6] Running YOLO cow detection (conf=0.5)...
  Detected 23 cows in pixel coordinates

[4/6] Georeferencing detections...
  Georeferenced 23 detections

[5/6] Clustering cows into herds...
  Identified 3 herds
    H-000: 8 cows at (13.183300, 30.216700)
    H-001: 12 cows at (13.220000, 30.250000)
    H-002: 3 cows at (13.100000, 30.300000)

[6/6] Predicting herd movements (24h horizon)...
  Generated predictions for 3 herds

✓ Results saved to: results.json
```

## Common Issues

### Issue: "YOLO model not found"

**Fix:**
```bash
# Check if model exists
ls -lh /Users/syonbhushan/Downloads/TKS-UN/cow_geolocation_ai/runs/detect/runs/train/cow_detector_cpu/weights/best.pt

# If file exists, check .env file
cat /Users/syonbhushan/Downloads/TKS-P/.env | grep YOLO
```

Should show:
```
YOLO_MODEL_PATH=/Users/syonbhushan/Downloads/TKS-UN/.../best.pt
```

### Issue: "Could not connect to backend"

**Check if backend is running:**
```bash
curl http://localhost:8000/health
```

Should return:
```json
{"status": "healthy", "models_loaded": true}
```

If not running, start it:
```bash
cd /Users/syonbhushan/Downloads/TKS-P/backend
python app.py
```

### Issue: "No cows detected" (but there are cows in image)

**Try lower confidence threshold:**
```bash
# Web interface: Settings → Minimum Confidence → 50%

# API:
curl -X POST http://localhost:8000/api/detect \
  -F "file=@photo.jpg" \
  -F "conf_threshold=0.3"  # Lower threshold
```

### Issue: "Import errors" when running

**Install missing dependencies:**
```bash
cd /Users/syonbhushan/Downloads/TKS-P/backend
pip install -r requirements.txt
```

## Next Steps

### 1. Test with Your Own Images

Try different types of images:
- ✅ Drone photos of cattle
- ✅ Satellite imagery
- ✅ Ground-level photos
- ✅ Different lighting conditions

### 2. Adjust Detection Settings

Experiment with confidence thresholds:
- **High confidence (0.7-0.9):** Fewer false positives
- **Medium confidence (0.5-0.7):** Balanced (recommended)
- **Low confidence (0.3-0.5):** Catch more cows, but more false positives

### 3. Set Up Georeferencing

For accurate GPS coordinates:

**Option A: Use GeoTIFF images**
- Satellite imagery usually comes as GeoTIFF
- Automatic coordinate extraction

**Option B: Provide manual bounds**
- Settings → Manual Bounds
- Enter North/South/East/West coordinates
- Use Google Maps to find coordinates

### 4. Explore Predictions

Once you have detections:
- Switch between focus modes: "All Cows" vs "Conflict Areas"
- Adjust time horizon: 6h, 12h, 24h, 48h
- Watch prediction paths on the map

### 5. Production Use

For ongoing monitoring:
- Set up automatic image capture (drone, satellite)
- Schedule regular detections (cron job)
- Configure alerts for conflict areas
- Store results in database

## Example Workflow

```bash
# 1. Start backend
cd /Users/syonbhushan/Downloads/TKS-P/backend
python app.py &

# 2. Wait for model to load
sleep 5

# 3. Run detection on image
python detect_and_predict.py \
  --image ~/Desktop/cattle_drone_photo.jpg \
  --bounds 13.30,13.10,30.40,30.20 \
  --conf 0.6 \
  --horizon 24 \
  --output ~/Desktop/cattle_results.json

# 4. View results
cat ~/Desktop/cattle_results.json | jq '.herds'

# 5. Open in browser for visualization
python -m http.server 3000 &
open http://localhost:3000/cow-tracker.html
```

## Resources

- **Full Documentation:** `README.md`
- **Georeferencing Guide:** `GEOREFERENCING_GUIDE.md`
- **Model Details:** `MODEL_INTEGRATION.md`
- **Usage Examples:** `EXAMPLE_USAGE.md`
- **API Docs:** http://localhost:8000/docs (when backend running)

## Support

**Test your setup:**
```bash
cd backend && python test_model.py
```

**Check API health:**
```bash
curl http://localhost:8000/health
```

**View logs:**
Backend logs show detailed information about model loading and detection results.

---

**You're all set! 🎉**

Your cattle detection model is integrated and ready to use!
