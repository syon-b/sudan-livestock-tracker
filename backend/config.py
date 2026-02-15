import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    # API Settings
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))

    # Model Paths
    YOLO_MODEL_PATH: str = os.getenv("YOLO_MODEL_PATH", "backend/models/cow_detector_v3.pkl")
    LSTM_MODEL_PATH: str = os.getenv("LSTM_MODEL_PATH", "backend/models/movement_predictor_lstm.pkl")
    SKLEARN_MODEL_PATH: str = os.getenv("SKLEARN_MODEL_PATH", "backend/models/cattle_movement_model.pkl")

    # Sentinel Hub API
    SENTINEL_CLIENT_ID: str = os.getenv("SENTINEL_CLIENT_ID", "")
    SENTINEL_CLIENT_SECRET: str = os.getenv("SENTINEL_CLIENT_SECRET", "")

    # Redis Cache
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379")

    # Data directories
    CACHE_DIR: str = "backend/data/cache"
    UPLOADS_DIR: str = "backend/data/uploads"

    # Grid features for movement risk prediction
    GRID_FEATURES_PATH: str = os.getenv("GRID_FEATURES_PATH", "backend/data/grid_features.csv")

settings = Settings()
