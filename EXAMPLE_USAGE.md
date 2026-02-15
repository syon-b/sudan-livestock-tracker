# Example Usage - Complete Workflow

This guide shows practical examples of using the Sudan Livestock Tracker system.

## Example 1: GeoTIFF from Sentinel-2

### Scenario
You have a Sentinel-2 satellite image of a grazing area in Sudan.

### Steps

#### 1. Download Sentinel-2 imagery
```bash
# Use Copernicus Open Access Hub or Earth Explorer
# File: S2A_MSIL2A_20260213T081611_N0500_R121_T36RUU_20260213T120429.tif
# Area: 13.1°N to 13.3°N, 30.2°E to 30.4°E
```

#### 2. Run detection via API
```bash
curl -X POST http://localhost:8000/api/detect \
  -F "file=@sentinel2_sudan.tif" \
  -F "conf_threshold=0.7" \
  > detections.json
```

#### 3. Check results
```bash
cat detections.json | jq '.metadata'
{
  "image_size": {"width": 10980, "height": 10980},
  "bounds": {
    "north": 13.30,
    "south": 13.10,
    "east": 30.40,
    "west": 30.20
  },
  "is_geotiff": true
}

# 156 cows detected across 8 herds
cat detections.json | jq '.total_count'
156
```

#### 4. Predict movements
```python
import requests

# Get herds from detection
with open('detections.json') as f:
    data = json.load(f)

# Predict for first herd
herd = data['herds'][0]
response = requests.post('http://localhost:8000/api/predict', json={
    'herd_id': herd['id'],
    'detections': herd['detections'],
    'time_horizon_hours': 24
})

predictions = response.json()
print(f"Predicted path for {herd['id']}:")
for pred in predictions['predictions']:
    print(f"  {pred['time_offset_hours']}h: ({pred['lat']:.6f}, {pred['lng']:.6f})")
```

Output:
```
Predicted path for H-001:
  0h: (13.183300, 30.216700)
  6h: (13.203300, 30.241700)
  12h: (13.223300, 30.266700)
  18h: (13.243300, 30.291700)
  24h: (13.263300, 30.316700)
```

---

## Example 2: Drone Photo with Manual Bounds

### Scenario
You have a drone photo from a field survey but it's not georeferenced.

### Steps

#### 1. Determine bounds
Use Google Maps:
- Top-left corner: Right-click → "13.2500, 30.2800"
- Bottom-right corner: "13.2300, 30.3000"

Bounds:
- North: 13.25
- South: 13.23
- East: 30.30
- West: 30.28

#### 2. Upload via frontend
1. Open http://localhost:3000/cow-tracker.html
2. Go to **Settings** tab
3. Fill in **Manual Bounds**:
   - North: 13.25
   - South: 13.23
   - East: 30.30
   - West: 30.28
4. Select file: `drone_photo_20260213.jpg`
5. Click **Detect Cows**

#### 3. Results
```
✓ Detected 45 cows in 3 herds!

Image: drone_photo_20260213.jpg
Georeferencing: Manual bounds
```

---

## Example 3: Complete Pipeline Script

### Scenario
Process multiple images in batch and generate report.

```python
#!/usr/bin/env python3
import sys
from pathlib import Path

# Run complete pipeline
from backend.detect_and_predict import main

if __name__ == '__main__':
    # Process GeoTIFF
    sys.argv = [
        'detect_and_predict.py',
        '--image', 'satellite.tif',
        '--conf', '0.6',
        '--horizon', '24',
        '--output', 'results_geotiff.json'
    ]
    main()

    # Process drone photo with manual bounds
    sys.argv = [
        'detect_and_predict.py',
        '--image', 'drone_photo.jpg',
        '--bounds', '13.25,13.23,30.30,30.28',
        '--conf', '0.7',
        '--horizon', '12',
        '--output', 'results_drone.json'
    ]
    main()
```

Output:
```
================================================================================
COW DETECTION AND PREDICTION PIPELINE
================================================================================

[1/6] Loading models...
  Using mock mode (no models loaded)

[2/6] Loading satellite image: satellite.tif
  Image size: 10980 x 10980
  Image shape: (10980, 10980, 3)

[3/6] Running YOLO cow detection (conf=0.6)...
  Detected 156 cows in pixel coordinates
  Sample detection: x=5490.0, y=3270.0, conf=0.92

[4/6] Georeferencing detections...
  Using GeoTIFF bounds: {'north': 13.3, 'south': 13.1, 'east': 30.4, 'west': 30.2}
  Georeferenced 156 detections
  Sample: lat=13.230000, lng=30.300000, conf=0.92

[5/6] Clustering cows into herds...
  Identified 8 herds
    H-000: 23 cows at (13.183300, 30.216700)
    H-001: 31 cows at (13.220000, 30.250000)
    H-002: 18 cows at (13.100000, 30.300000)
    ...

[6/6] Predicting herd movements (24h horizon)...

  Predicting for H-000 (23 cows)...
    Generated 5 prediction points:
       0h: (13.183300, 30.216700) confidence=1.00
       6h: (13.203300, 30.241700) confidence=0.94
      12h: (13.223300, 30.266700) confidence=0.89
      18h: (13.243300, 30.291700) confidence=0.85
      24h: (13.263300, 30.316700) confidence=0.81

================================================================================
PIPELINE COMPLETE
================================================================================
  Detected cows: 156
  Identified herds: 8
  Predictions generated: 8 herds

  Results saved to: results_geotiff.json
```

---

## Example 4: Conflict Detection

### Scenario
Check if herds are on collision course.

```python
import requests

# Get predictions for all herds
herd_ids = ['H-000', 'H-001', 'H-002', 'H-003']

# Analyze conflicts
response = requests.get(
    'http://localhost:8000/api/analysis/conflicts',
    params={
        'herds': ','.join(herd_ids),
        'horizon': '24h'
    }
)

conflicts = response.json()

print(f"Found {len(conflicts)} conflict zones:\n")
for conf in conflicts:
    print(f"🔴 Risk {conf['risk_score']}/10")
    print(f"   Location: ({conf['lat']:.6f}, {conf['lng']:.6f})")
    print(f"   Herds: {', '.join(conf['herd_ids'])}")
    print(f"   Time until: {conf['estimated_time']}")
    print()
```

Output:
```
Found 2 conflict zones:

🔴 Risk 7.5/10
   Location: (13.235000, 30.265000)
   Herds: H-000, H-001
   Time until: 12h

🟡 Risk 3.2/10
   Location: (13.150000, 30.310000)
   Herds: H-002, H-003
   Time until: 36h
```

---

## Example 5: Real-time Monitoring

### Scenario
Monitor livestock movements every 6 hours.

```python
#!/usr/bin/env python3
import time
import schedule
import requests
from datetime import datetime

def monitor_livestock():
    """Run detection and prediction every 6 hours"""
    print(f"\n[{datetime.now()}] Running livestock monitoring...")

    # Fetch latest satellite imagery (mock for this example)
    # In production, fetch from Sentinel-2 API

    # Run detection
    response = requests.post(
        'http://localhost:8000/api/detect',
        files={'file': open('latest_satellite.tif', 'rb')}
    )
    detections = response.json()

    # Analyze conflicts
    herd_ids = [h['id'] for h in detections['herds']]
    conflicts = requests.get(
        'http://localhost:8000/api/analysis/conflicts',
        params={'herds': ','.join(herd_ids), 'horizon': '24h'}
    ).json()

    # Alert if high-risk conflicts
    high_risk = [c for c in conflicts if c['risk_score'] >= 7]

    if high_risk:
        print(f"⚠️  WARNING: {len(high_risk)} high-risk conflicts detected!")
        for conf in high_risk:
            print(f"   Herds {conf['herd_ids']} will converge in {conf['estimated_time']}")
            # Send email/SMS alert here
    else:
        print(f"✓ No high-risk conflicts. {len(detections['herds'])} herds monitored.")

# Schedule every 6 hours
schedule.every(6).hours.do(monitor_livestock)

# Run once immediately
monitor_livestock()

# Keep running
while True:
    schedule.run_pending()
    time.sleep(60)
```

---

## Example 6: Visualization with Matplotlib

### Scenario
Create static map visualization of predictions.

```python
import json
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

# Load results
with open('results.json') as f:
    data = json.load(f)

# Create plot
fig, ax = plt.subplots(figsize=(12, 10))

# Plot individual cows
cows = data['detections']['individual_cows']
ax.scatter(
    [c['lng'] for c in cows],
    [c['lat'] for c in cows],
    s=10, c='orange', alpha=0.5, label='Individual Cows'
)

# Plot herds with predictions
colors = ['red', 'blue', 'green', 'purple', 'brown', 'pink', 'gray', 'olive']

for i, pred in enumerate(data['predictions']):
    color = colors[i % len(colors)]

    # Current position
    ax.scatter(
        pred['current_position']['lng'],
        pred['current_position']['lat'],
        s=200, c=color, marker='o', edgecolors='white', linewidths=2,
        label=f"{pred['herd_id']} ({pred['count']} cows)"
    )

    # Predicted path
    path_lngs = [p['lng'] for p in pred['predictions']]
    path_lats = [p['lat'] for p in pred['predictions']]
    ax.plot(path_lngs, path_lats, color=color, linestyle='--', linewidth=2, alpha=0.7)

    # Add time labels
    for p in pred['predictions'][1:]:  # Skip current position
        ax.text(p['lng'], p['lat'], f"{p['time_offset_hours']}h",
                fontsize=8, ha='center', va='bottom')

# Labels and styling
ax.set_xlabel('Longitude (°E)')
ax.set_ylabel('Latitude (°N)')
ax.set_title('Sudan Livestock Tracker - Herd Movements & Predictions')
ax.legend(loc='upper right', fontsize=9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('livestock_predictions.png', dpi=300)
print("Saved visualization to livestock_predictions.png")
```

---

## Example 7: Integration with Database

### Scenario
Store historical data for trend analysis.

```python
import sqlite3
from datetime import datetime

# Create database
conn = sqlite3.connect('livestock_tracker.db')
cursor = conn.cursor()

# Create tables
cursor.execute('''
    CREATE TABLE IF NOT EXISTS detections (
        id INTEGER PRIMARY KEY,
        timestamp TEXT,
        lat REAL,
        lng REAL,
        confidence REAL,
        herd_id TEXT
    )
''')

cursor.execute('''
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY,
        timestamp TEXT,
        herd_id TEXT,
        time_offset_hours INTEGER,
        lat REAL,
        lng REAL,
        confidence REAL
    )
''')

# Insert detections
timestamp = datetime.now().isoformat()

for herd in data['herds']:
    for cow in herd['detections']:
        cursor.execute('''
            INSERT INTO detections (timestamp, lat, lng, confidence, herd_id)
            VALUES (?, ?, ?, ?, ?)
        ''', (timestamp, cow['lat'], cow['lng'], cow['confidence'], herd['id']))

# Insert predictions
for pred_data in data['predictions']:
    herd_id = pred_data['herd_id']
    for pred in pred_data['predictions']:
        cursor.execute('''
            INSERT INTO predictions (timestamp, herd_id, time_offset_hours, lat, lng, confidence)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (timestamp, herd_id, pred['time_offset_hours'],
              pred['lat'], pred['lng'], pred['confidence']))

conn.commit()
conn.close()

print(f"✓ Stored {len(data['detections']['individual_cows'])} detections")
print(f"✓ Stored {sum(len(p['predictions']) for p in data['predictions'])} predictions")
```

---

## Tips for Production Use

1. **Use GeoTIFF when possible** - automatic georeferencing is more accurate
2. **Validate bounds** - Always verify coordinates on a map before processing
3. **Monitor confidence scores** - Filter detections below 0.7 confidence
4. **Cache satellite imagery** - Avoid re-downloading the same tiles
5. **Set up alerts** - Email/SMS when high-risk conflicts detected
6. **Store historical data** - Track herd movements over time
7. **Regular updates** - Run detection every 6-12 hours for fresh data
8. **GPU acceleration** - Use CUDA-enabled PyTorch for faster inference
9. **Backup predictions** - Save results to database for audit trail
10. **Monitor performance** - Log detection accuracy and prediction errors
