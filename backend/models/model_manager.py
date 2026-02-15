import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelManager:
    """Singleton class to manage YOLO, LSTM, and sklearn movement models"""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelManager, cls).__new__(cls)
            cls._instance.yolo_model = None
            cls._instance.lstm_model = None
            cls._instance.sklearn_model = None
            cls._instance.sklearn_imputer = None
            cls._instance.sklearn_features = None
            cls._instance.models_loaded = False
        return cls._instance

    def _resolve_path(self, path: str) -> Path:
        """Resolve model path, handling both absolute and relative paths"""
        p = Path(path)

        # If absolute, return as is
        if p.is_absolute():
            return p

        # If relative, try multiple locations
        # 1. Try as-is (relative to current directory)
        if p.exists():
            return p

        # 2. Try relative to backend/ directory
        backend_dir = Path(__file__).parent.parent
        backend_relative = backend_dir / path
        if backend_relative.exists():
            return backend_relative

        # 3. Try without "backend/" prefix if path starts with it
        if path.startswith("backend/"):
            without_prefix = Path(path.replace("backend/", "", 1))
            if without_prefix.exists():
                return without_prefix

            # Also try from backend dir
            backend_relative_no_prefix = backend_dir / without_prefix
            if backend_relative_no_prefix.exists():
                return backend_relative_no_prefix

        # 4. Try from project root
        project_root = backend_dir.parent
        project_relative = project_root / path
        if project_relative.exists():
            return project_relative

        # Return original path (will fail if doesn't exist)
        return p

    def load_models(self, yolo_path: str, lstm_path: str, sklearn_path: Optional[str] = None):
        """Load YOLO detector, LSTM predictor, and sklearn movement models"""
        if self.models_loaded:
            logger.info("Models already loaded")
            return

        try:
            # Load YOLOv8 model (.pt or .pkl format)
            logger.info(f"Loading YOLOv8 detector from {yolo_path}")
            yolo_resolved = self._resolve_path(yolo_path)
            if yolo_resolved.exists():
                try:
                    from ultralytics import YOLO

                    # YOLOv8 supports both .pt and .pkl formats
                    self.yolo_model = YOLO(str(yolo_resolved))

                    # Log model info
                    logger.info(f"✓ YOLOv8 model loaded successfully")
                    logger.info(f"  Model type: {type(self.yolo_model).__name__}")
                    logger.info(f"  Model file: {Path(yolo_path).name}")

                    # Try to get model details if available
                    try:
                        if hasattr(self.yolo_model, 'model'):
                            logger.info(f"  Task: {self.yolo_model.task if hasattr(self.yolo_model, 'task') else 'detection'}")
                    except:
                        pass

                except Exception as e:
                    logger.warning(f"Could not load YOLO model: {e}. Using mock mode.")
                    logger.exception("Full error:")
                    self.yolo_model = None
            else:
                logger.warning(f"YOLO model not found at {yolo_path}. Using mock mode.")
                self.yolo_model = None

            # Load LSTM predictor
            logger.info(f"Loading LSTM predictor from {lstm_path}")
            lstm_resolved = self._resolve_path(lstm_path)
            if lstm_resolved.exists():
                try:
                    with open(lstm_resolved, 'rb') as f:
                        self.lstm_model = pickle.load(f)
                    logger.info("LSTM model loaded successfully")
                except Exception as e:
                    logger.warning(f"Could not load LSTM model: {e}. Using mock mode.")
                    self.lstm_model = None
            else:
                logger.warning(f"LSTM model not found at {lstm_path}. Using mock mode.")
                self.lstm_model = None

            # Load sklearn movement model
            if sklearn_path:
                logger.info(f"Loading sklearn movement model from {sklearn_path}")
                sklearn_resolved = self._resolve_path(sklearn_path)
                if sklearn_resolved.exists():
                    try:
                        with open(sklearn_resolved, 'rb') as f:
                            sklearn_data = pickle.load(f)

                        # Extract components from pickle
                        if isinstance(sklearn_data, dict):
                            self.sklearn_model = sklearn_data.get('model')
                            self.sklearn_imputer = sklearn_data.get('imputer')
                            self.sklearn_features = sklearn_data.get('features', [])

                            logger.info("✓ Sklearn movement model loaded successfully")
                            logger.info(f"  Model type: {type(self.sklearn_model).__name__}")
                            logger.info(f"  Features: {self.sklearn_features}")
                            logger.info(f"  Imputer: {type(self.sklearn_imputer).__name__ if self.sklearn_imputer else 'None'}")
                        else:
                            # Old format - just the model
                            self.sklearn_model = sklearn_data
                            logger.info("✓ Sklearn model loaded (no imputer/features in pickle)")

                    except Exception as e:
                        logger.warning(f"Could not load sklearn model: {e}. Movement risk predictions disabled.")
                        logger.exception("Full error:")
                        self.sklearn_model = None
                else:
                    logger.warning(f"Sklearn model not found at {sklearn_path}. Movement risk predictions disabled.")
                    self.sklearn_model = None

            self.models_loaded = True
            logger.info("Model loading complete")

        except Exception as e:
            logger.error(f"Error loading models: {e}")
            raise

    def detect_cows(self, image_array: np.ndarray, conf_threshold: float = 0.5) -> List[Dict[str, Any]]:
        """
        Run YOLO detection on image

        Args:
            image_array: NumPy array of image (H, W, C)
            conf_threshold: Confidence threshold for detections

        Returns:
            List of detections with x, y, bbox, confidence
        """
        if self.yolo_model is None:
            # Mock detections for testing
            logger.info("Using mock cow detections")
            return self._generate_mock_detections()

        try:
            results = self.yolo_model.predict(
                image_array,
                conf=conf_threshold,
                verbose=False
            )

            detections = []
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    detections.append({
                        'x': (x1 + x2) / 2,
                        'y': (y1 + y2) / 2,
                        'bbox': [x1, y1, x2, y2],
                        'confidence': float(box.conf[0])
                    })

            logger.info(f"Detected {len(detections)} cows")
            return detections

        except Exception as e:
            logger.error(f"Error during detection: {e}")
            return self._generate_mock_detections()

    def predict_movement(self, detections: List[Dict], time_horizon_hours: int = 24,
                        grid_features: Dict = None) -> List[Dict[str, Any]]:
        """
        Predict future herd movement using movement predictor model

        Args:
            detections: List of current detections with lat/lng
            time_horizon_hours: How far ahead to predict (6, 12, 24, 48)
            grid_features: Optional environmental features from grid

        Returns:
            List of predictions with time_offset_hours, lat, lng, confidence
        """
        if self.lstm_model is None or len(detections) == 0:
            # Mock predictions
            logger.info("Using mock movement predictions")
            return self._generate_mock_predictions(detections, time_horizon_hours)

        try:
            # Check if we have the new movement predictor
            if isinstance(self.lstm_model, dict) and 'model' in self.lstm_model:
                # New model format
                actual_model = self.lstm_model['model']
                features_needed = self.lstm_model.get('features', [])

                logger.info(f"Using trained movement predictor (needs {len(features_needed)} features)")

                # Calculate current position (centroid)
                avg_lat = np.mean([d.get('lat', d.get('lng', 0)) for d in detections])
                avg_lng = np.mean([d.get('lng', d.get('lon', 0)) for d in detections])

                # Get environmental features from grid if provided
                ndvi = grid_features.get('ndvi', 0.5) if grid_features else 0.5
                water_dist = grid_features.get('water_distance_km', 3.0) if grid_features else 3.0

                # Get current time
                import datetime
                current_hour = datetime.datetime.now().hour

                # Build feature vector
                # ['current_lat', 'current_lon', 'ndvi', 'water_distance_km', 'time_of_day',
                #  'prev_lat_delta', 'prev_lon_delta', 'temperature_celsius', 'herd_size']
                feature_vector = np.array([[
                    avg_lat,           # current_lat
                    avg_lng,           # current_lon
                    ndvi,              # ndvi
                    water_dist,        # water_distance_km
                    current_hour,      # time_of_day
                    0.0,              # prev_lat_delta (assume no prior movement)
                    0.0,              # prev_lon_delta
                    30.0,             # temperature_celsius (assume moderate)
                    len(detections)   # herd_size
                ]])

                # Generate predictions for multiple time steps
                predictions = []
                time_steps = [0, 6, 12, 18, 24, 30, 36, 42, 48]
                time_steps = [t for t in time_steps if t <= time_horizon_hours]

                current_lat, current_lng = avg_lat, avg_lng

                for step, hours in enumerate(time_steps):
                    if step == 0:
                        # Current position
                        predictions.append({
                            'time_offset_hours': 0,
                            'lat': float(current_lat),
                            'lng': float(current_lng),
                            'confidence': 1.0
                        })
                    else:
                        # Update feature vector with new position and time
                        feature_vector[0, 0] = current_lat  # Update current_lat
                        feature_vector[0, 1] = current_lng  # Update current_lon
                        feature_vector[0, 4] = (current_hour + hours) % 24  # Update time

                        # Predict next position
                        pred = actual_model.predict(feature_vector)
                        new_lat, new_lng = pred[0][0], pred[0][1]

                        # Update movement deltas for next iteration
                        feature_vector[0, 5] = new_lat - current_lat  # prev_lat_delta
                        feature_vector[0, 6] = new_lng - current_lng  # prev_lon_delta

                        # Confidence decreases with time
                        confidence = 1.0 / (1 + 0.1 * step)

                        predictions.append({
                            'time_offset_hours': hours,
                            'lat': float(new_lat),
                            'lng': float(new_lng),
                            'confidence': float(confidence)
                        })

                        # Update current position for next iteration
                        current_lat, current_lng = new_lat, new_lng

                return predictions

            else:
                # Old LSTM format (not implemented)
                logger.warning("Old LSTM model format not supported, using mock predictions")
                return self._generate_mock_predictions(detections, time_horizon_hours)

        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            return self._generate_mock_predictions(detections, time_horizon_hours)

    def _prepare_lstm_input(self, detections: List[Dict]) -> np.ndarray:
        """Prepare input sequence for LSTM model"""
        # Simple approach: use centroid and timestamp features
        features = []
        avg_lat = np.mean([d['lat'] for d in detections])
        avg_lng = np.mean([d['lng'] for d in detections])

        # Create a simple feature vector (will need adjustment based on actual model)
        features = [avg_lat, avg_lng, len(detections), 0.0]  # lat, lng, count, time_of_day

        # Pad to expected size (assume 40 features = 10 timesteps * 4 features)
        while len(features) < 40:
            features.insert(0, 0)

        return np.array(features[:40])

    def _update_sequence(self, sequence: np.ndarray, new_lat: float, new_lng: float) -> np.ndarray:
        """Update sequence with new prediction"""
        # Shift sequence and add new values
        new_sequence = sequence[4:]  # Remove oldest 4 features
        new_features = [new_lat, new_lng, 0, 0]  # Add new prediction
        return np.concatenate([new_sequence, new_features])

    def _generate_mock_detections(self) -> List[Dict[str, Any]]:
        """Generate mock detections for testing"""
        # Generate random detections around Sudan coordinates
        base_lat, base_lng = 13.1833, 30.2167
        detections = []

        for i in range(np.random.randint(30, 80)):
            detections.append({
                'x': float(np.random.randint(100, 900)),
                'y': float(np.random.randint(100, 900)),
                'bbox': [0, 0, 100, 100],
                'confidence': float(np.random.uniform(0.6, 0.95)),
                'lat': base_lat + np.random.uniform(-0.1, 0.1),
                'lng': base_lng + np.random.uniform(-0.1, 0.1)
            })

        return detections

    def _generate_mock_predictions(self, detections: List[Dict], time_horizon_hours: int) -> List[Dict[str, Any]]:
        """Generate mock movement predictions"""
        if len(detections) == 0:
            # Use default Sudan coordinates
            start_lat, start_lng = 13.1833, 30.2167
        else:
            start_lat = np.mean([d['lat'] for d in detections])
            start_lng = np.mean([d['lng'] for d in detections])

        predictions = []
        time_steps = [0, 6, 12, 18, 24, 30, 36, 42, 48]
        time_steps = [t for t in time_steps if t <= time_horizon_hours]

        for step, hours in enumerate(time_steps):
            # Simulate gradual movement northeast
            lat = start_lat + (step * 0.02)
            lng = start_lng + (step * 0.025)
            confidence = 1.0 / (1 + 0.1 * step)

            predictions.append({
                'time_offset_hours': hours,
                'lat': float(lat),
                'lng': float(lng),
                'confidence': float(confidence)
            })

        return predictions

# Global instance
model_manager = ModelManager()
