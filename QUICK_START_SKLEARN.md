# Quick Start: Sklearn Movement Risk Prediction

## Current Status ✓

**All tests passing!** The sklearn pipeline is fully operational with sample data.

## What You Have Now

```
✓ Grid features loader (KDTree spatial search)
✓ Movement prediction service
✓ REST API endpoints
✓ Complete test suite
✓ Sample data for testing
```

## Test It Right Now

```bash
cd /Users/syonbhushan/Downloads/TKS-P/backend
python test_sklearn_pipeline.py
```

Expected output:
```
🎉 All tests passed! Pipeline is ready to use.
```

## Start the API Server

```bash
cd /Users/syonbhushan/Downloads/TKS-P/backend
python app.py
```

Then test with:
```bash
curl http://localhost:8000/api/movement-risk/test
```

## Using with Real Data

Currently using **sample data**. To use your trained model:

### Step 1: Replace the Sklearn Model

Replace this file:
```
backend/models/cattle_movement_model.pkl
```

Your model must be a pickle file with this structure:
```python
{
    'model': <your_trained_sklearn_model>,
    'imputer': <your_sklearn_imputer>,
    'features': ['ndvi_t_minus_1', 'ndvi_delta', 'water_distance_km']
}
```

### Step 2: Replace the Grid Features

Replace this file:
```
backend/data/grid_features.csv
```

Your CSV must have these columns:
```csv
cell_id,timestamp,lat,lon,ndvi_recent,water_distance_km
1,2024-01-01,13.1833,30.2167,0.45,2.5
2,2024-01-01,13.1850,30.2180,0.52,3.1
...
```

Required columns:
- `cell_id` - Unique cell identifier
- `lat` - Cell latitude
- `lon` - Cell longitude
- `ndvi_recent` - Current NDVI value
- `water_distance_km` - Distance to nearest water source

Optional columns (for better predictions):
- `timestamp` - When the data was captured
- `ndvi_previous` - NDVI from previous time period

### Step 3: Test with Your Data

```bash
python backend/test_sklearn_pipeline.py
```

If all tests pass, you're ready!

## API Usage Example

```bash
curl -X POST http://localhost:8000/api/movement-risk \
  -H "Content-Type: application/json" \
  -d '{
    "detections": [
      {"lat": 13.1833, "lon": 30.2167},
      {"lat": 13.2200, "lon": 30.2500}
    ]
  }'
```

Response:
```json
{
  "predictions": [
    {
      "input_lat": 13.1833,
      "input_lon": 30.2167,
      "matched_cell_id": 1,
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

## File Locations

```
backend/
├── models/
│   └── cattle_movement_model.pkl  ← Your trained sklearn model
├── data/
│   └── grid_features.csv          ← Your environmental grid data
├── test_sklearn_pipeline.py        ← Run this to test
└── app.py                          ← Run this to start API server
```

## Common Commands

**Test the pipeline:**
```bash
python backend/test_sklearn_pipeline.py
```

**Start the API server:**
```bash
python backend/app.py
```

**Test the API:**
```bash
curl http://localhost:8000/api/movement-risk/test
```

**Check grid statistics:**
```bash
curl http://localhost:8000/api/movement-risk/grid-info
```

## What Happens in the Pipeline

1. **YOLO detects cows** → Get lat/lon coordinates
2. **Grid lookup** → Find nearest cell in grid_features.csv (using KDTree)
3. **Extract features** → Get NDVI and water distance from that cell
4. **Construct feature vector** → Build [ndvi_t_minus_1, ndvi_delta, water_distance_km]
5. **Apply imputer** → Handle any missing values
6. **Predict** → Use your trained sklearn model
7. **Return risk score** → JSON response with movement risk

## Important Notes

- **Lat/lon coordinates are ONLY used for grid lookup**
- They are **NOT** passed to the sklearn model
- The model uses environmental features (NDVI, water distance)
- Grid can have millions of cells (KDTree is very efficient)

## Need Help?

- Full guide: `SKLEARN_PIPELINE_GUIDE.md`
- Status report: `SKLEARN_PIPELINE_STATUS.md`
- Test results: `backend/test_predictions.json`

## Production Checklist

- [ ] Replace sample sklearn model with your trained model
- [ ] Replace sample grid_features.csv with your real grid
- [ ] Run `python backend/test_sklearn_pipeline.py` successfully
- [ ] Test API with `curl http://localhost:8000/api/movement-risk/test`
- [ ] Integrate with frontend (see SKLEARN_PIPELINE_GUIDE.md)
- [ ] Set up monitoring and logging
- [ ] Configure error alerts

---

**Status:** Ready to use with sample data ✓
**Next step:** Replace sample files with your real model and grid data
