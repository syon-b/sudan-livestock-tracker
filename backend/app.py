from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import logging

from config import settings
from models.model_manager import model_manager
from api import detection, prediction, imagery, analysis, movement_risk

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Sudan Livestock Tracker API",
    description="API for cow detection and movement prediction",
    version="1.0.0"
)

# CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models on startup
@app.on_event("startup")
async def startup_event():
    """Load ML models and grid features when server starts"""
    logger.info("Starting Sudan Livestock Tracker API")
    logger.info(f"Loading models from:")
    logger.info(f"  YOLO: {settings.YOLO_MODEL_PATH}")
    logger.info(f"  LSTM: {settings.LSTM_MODEL_PATH}")
    logger.info(f"  Sklearn: {settings.SKLEARN_MODEL_PATH}")

    try:
        model_manager.load_models(
            yolo_path=settings.YOLO_MODEL_PATH,
            lstm_path=settings.LSTM_MODEL_PATH,
            sklearn_path=settings.SKLEARN_MODEL_PATH
        )
        logger.info("Model loading complete")
    except Exception as e:
        logger.warning(f"Model loading failed (will use mock mode): {e}")

    # Load grid features for movement risk prediction
    logger.info(f"Loading grid features from: {settings.GRID_FEATURES_PATH}")
    try:
        from utils.grid_features_loader import grid_features_loader
        if grid_features_loader.load():
            logger.info("✓ Grid features loaded successfully")
        else:
            logger.warning("Grid features loading failed. Movement risk predictions disabled.")
    except Exception as e:
        logger.warning(f"Could not load grid features: {e}")

# Include API routers
app.include_router(detection.router, prefix="/api", tags=["Detection"])
app.include_router(prediction.router, prefix="/api", tags=["Prediction"])
app.include_router(imagery.router, prefix="/api", tags=["Imagery"])
app.include_router(analysis.router, prefix="/api", tags=["Analysis"])
app.include_router(movement_risk.router, prefix="/api", tags=["Movement Risk"])

# Root endpoint
@app.get("/")
async def root():
    """API status endpoint"""
    return {
        "status": "active",
        "message": "Sudan Livestock Tracker API",
        "version": "1.0.0",
        "endpoints": {
            "detection": "/api/detect",
            "prediction": "/api/predict",
            "imagery_upload": "/api/imagery/upload",
            "sentinel2": "/api/imagery/sentinel2",
            "conflicts": "/api/analysis/conflicts",
            "movement_risk": "/api/movement-risk",
            "movement_risk_test": "/api/movement-risk/test"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models_loaded": model_manager.models_loaded
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=True
    )
