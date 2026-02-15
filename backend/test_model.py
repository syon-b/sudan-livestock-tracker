#!/usr/bin/env python3
"""
Test script to verify the cow detection model loads and runs correctly
"""

import sys
import logging
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent))

from config import settings
from models.model_manager import model_manager
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    logger.info("=" * 80)
    logger.info("COW DETECTION MODEL TEST")
    logger.info("=" * 80)

    # Load models
    logger.info(f"\nAttempting to load YOLO model from:")
    logger.info(f"  {settings.YOLO_MODEL_PATH}")

    try:
        model_manager.load_models(
            yolo_path=settings.YOLO_MODEL_PATH,
            lstm_path=settings.LSTM_MODEL_PATH
        )

        if model_manager.yolo_model is None:
            logger.error("❌ YOLO model failed to load")
            return False

        logger.info("\n✓ Model loaded successfully!")

        # Test detection with dummy image
        logger.info("\nTesting detection with dummy image...")
        test_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)

        logger.info(f"  Test image shape: {test_image.shape}")
        logger.info(f"  Test image dtype: {test_image.dtype}")

        # Run detection
        detections = model_manager.detect_cows(test_image, conf_threshold=0.25)

        logger.info(f"\n✓ Detection completed!")
        logger.info(f"  Found {len(detections)} detections")

        if len(detections) > 0:
            logger.info(f"\n  Sample detection:")
            det = detections[0]
            logger.info(f"    x: {det.get('x', 'N/A')}")
            logger.info(f"    y: {det.get('y', 'N/A')}")
            logger.info(f"    confidence: {det.get('confidence', 'N/A')}")
            logger.info(f"    bbox: {det.get('bbox', 'N/A')}")

        # Model info
        logger.info("\n" + "=" * 80)
        logger.info("MODEL INFORMATION")
        logger.info("=" * 80)

        try:
            if hasattr(model_manager.yolo_model, 'names'):
                logger.info(f"Class names: {model_manager.yolo_model.names}")

            if hasattr(model_manager.yolo_model, 'model'):
                model = model_manager.yolo_model.model
                if hasattr(model, 'yaml'):
                    logger.info(f"Model config: {model.yaml}")

        except Exception as e:
            logger.info(f"Could not extract additional model info: {e}")

        logger.info("\n✓ All tests passed!")
        return True

    except Exception as e:
        logger.error(f"\n❌ Test failed with error:")
        logger.exception(e)
        return False


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
