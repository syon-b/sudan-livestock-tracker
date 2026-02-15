#!/usr/bin/env python3
"""
Complete detection and prediction pipeline

This script demonstrates the full workflow:
1. Load satellite image
2. Detect cows using YOLO (pixel coordinates)
3. Convert pixel coords to lat/lng using georeferencing
4. Cluster detections into herds
5. Predict future herd movements using LSTM

Usage:
    python detect_and_predict.py --image satellite.tif
    python detect_and_predict.py --image photo.jpg --bounds 13.3,13.1,30.4,30.2
"""

import argparse
import logging
from pathlib import Path
import json

from models.model_manager import model_manager
from utils.image_processing import SatelliteImageProcessor
from utils.geo_utils import Georeferencer
from services.clustering_service import cluster_cows_into_herds

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Cow detection and movement prediction pipeline')
    parser.add_argument('--image', required=True, help='Path to satellite image')
    parser.add_argument('--bounds', help='Manual bounds: north,south,east,west (for non-GeoTIFF)')
    parser.add_argument('--conf', type=float, default=0.5, help='YOLO confidence threshold')
    parser.add_argument('--horizon', type=int, default=24, choices=[6, 12, 24, 48],
                       help='Prediction time horizon in hours')
    parser.add_argument('--output', help='Output JSON file for results')
    parser.add_argument('--models', action='store_true', help='Load real models (otherwise use mock)')

    args = parser.parse_args()

    # Validate image exists
    if not Path(args.image).exists():
        logger.error(f"Image not found: {args.image}")
        return

    logger.info("=" * 80)
    logger.info("COW DETECTION AND PREDICTION PIPELINE")
    logger.info("=" * 80)

    # Step 1: Load models
    logger.info("\n[1/6] Loading models...")
    if args.models:
        model_manager.load_models(
            yolo_path='backend/models/cow_detector_v3.pkl',
            lstm_path='backend/models/movement_predictor_lstm.pkl'
        )
    else:
        logger.info("  Using mock mode (no models loaded)")

    # Step 2: Load and process satellite imagery
    logger.info(f"\n[2/6] Loading satellite image: {args.image}")
    processor = SatelliteImageProcessor(args.image)
    image_array, metadata = processor.load_image()

    logger.info(f"  Image size: {metadata['width']} x {metadata['height']}")
    logger.info(f"  Image shape: {image_array.shape}")

    # Step 3: Run YOLO detection (pixel coordinates)
    logger.info(f"\n[3/6] Running YOLO cow detection (conf={args.conf})...")
    detections_pixel = model_manager.detect_cows(image_array, args.conf)

    logger.info(f"  Detected {len(detections_pixel)} cows in pixel coordinates")
    if len(detections_pixel) > 0:
        sample = detections_pixel[0]
        logger.info(f"  Sample detection: x={sample['x']:.1f}, y={sample['y']:.1f}, conf={sample['confidence']:.2f}")

    # Step 4: Georeference (convert pixel coords to lat/lng)
    logger.info("\n[4/6] Georeferencing detections...")

    # Setup georeferencer
    if metadata.get('bounds'):
        logger.info(f"  Using GeoTIFF bounds: {metadata['bounds']}")
        georeferencer = Georeferencer(image_path=args.image)
    elif args.bounds:
        bounds_list = [float(x) for x in args.bounds.split(',')]
        bounds = {
            'north': bounds_list[0],
            'south': bounds_list[1],
            'east': bounds_list[2],
            'west': bounds_list[3]
        }
        logger.info(f"  Using manual bounds: {bounds}")
        georeferencer = Georeferencer(bounds=bounds)
    else:
        # Default to Sudan region
        bounds = {'north': 13.30, 'south': 13.10, 'east': 30.40, 'west': 30.20}
        logger.info(f"  Using default Sudan bounds: {bounds}")
        georeferencer = Georeferencer(bounds=bounds)

    # Convert all detections
    detections_geo = georeferencer.batch_pixel_to_latlon(
        detections_pixel,
        image_width=metadata['width'],
        image_height=metadata['height']
    )

    logger.info(f"  Georeferenced {len(detections_geo)} detections")
    if len(detections_geo) > 0:
        sample = detections_geo[0]
        logger.info(f"  Sample: lat={sample['lat']:.6f}, lng={sample['lng']:.6f}, conf={sample['confidence']:.2f}")

    # Step 5: Cluster into herds
    logger.info("\n[5/6] Clustering cows into herds...")
    herds = cluster_cows_into_herds(detections_geo, eps_meters=50, min_samples=5)

    logger.info(f"  Identified {len(herds)} herds")
    for herd in herds:
        logger.info(f"    {herd['id']}: {herd['count']} cows at ({herd['lat']:.6f}, {herd['lng']:.6f})")

    # Step 6: Predict movement for each herd
    logger.info(f"\n[6/6] Predicting herd movements ({args.horizon}h horizon)...")
    predictions_all = []

    for herd in herds:
        logger.info(f"\n  Predicting for {herd['id']} ({herd['count']} cows)...")

        predictions = model_manager.predict_movement(
            herd['detections'],
            args.horizon
        )

        logger.info(f"    Generated {len(predictions)} prediction points:")
        for pred in predictions:
            logger.info(
                f"      {pred['time_offset_hours']:2d}h: "
                f"({pred['lat']:.6f}, {pred['lng']:.6f}) "
                f"confidence={pred['confidence']:.2f}"
            )

        predictions_all.append({
            'herd_id': herd['id'],
            'current_position': {'lat': herd['lat'], 'lng': herd['lng']},
            'count': herd['count'],
            'predictions': predictions
        })

    # Summary
    logger.info("\n" + "=" * 80)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 80)
    logger.info(f"  Detected cows: {len(detections_geo)}")
    logger.info(f"  Identified herds: {len(herds)}")
    logger.info(f"  Predictions generated: {len(predictions_all)} herds")

    # Save results to JSON if requested
    if args.output:
        results = {
            'metadata': {
                'image': args.image,
                'image_size': {'width': metadata['width'], 'height': metadata['height']},
                'bounds': georeferencer.bounds,
                'is_geotiff': metadata.get('crs') is not None,
                'conf_threshold': args.conf,
                'time_horizon_hours': args.horizon
            },
            'detections': {
                'total_count': len(detections_geo),
                'individual_cows': detections_geo
            },
            'herds': herds,
            'predictions': predictions_all
        }

        output_path = Path(args.output)
        output_path.write_text(json.dumps(results, indent=2))
        logger.info(f"\n  Results saved to: {output_path}")

    logger.info("")


if __name__ == '__main__':
    main()
