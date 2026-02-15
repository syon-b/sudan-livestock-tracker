import numpy as np
from sklearn.cluster import DBSCAN
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)

def cluster_cows_into_herds(
    detections: List[Dict],
    eps_meters: float = 50,
    min_samples: int = 5
) -> List[Dict[str, Any]]:
    """
    Cluster cow detections into herds using DBSCAN

    Args:
        detections: List of dicts with 'lat', 'lng', 'confidence'
        eps_meters: Maximum distance between cows in same herd (meters)
        min_samples: Minimum cows to form a herd

    Returns:
        List of herd clusters with centroids and member counts
    """
    if len(detections) == 0:
        return []

    # Extract coordinates
    coords = np.array([[d['lat'], d['lng']] for d in detections])

    # Convert eps from meters to degrees (approximate)
    # 1 degree latitude ≈ 111 km
    # longitude varies by latitude
    avg_lat = np.mean(coords[:, 0])
    eps_lat = eps_meters / 111000
    eps_lng = eps_meters / (111000 * np.cos(np.radians(avg_lat)))
    eps_degrees = np.sqrt(eps_lat**2 + eps_lng**2)

    # Run DBSCAN clustering
    clustering = DBSCAN(eps=eps_degrees, min_samples=min_samples).fit(coords)

    # Build herd clusters
    herds = []
    cluster_ids = set(clustering.labels_)

    for cluster_id in cluster_ids:
        if cluster_id == -1:  # Outliers (noise points)
            continue

        # Get all detections in this cluster
        mask = clustering.labels_ == cluster_id
        cluster_coords = coords[mask]
        cluster_detections = [d for i, d in enumerate(detections) if mask[i]]

        # Calculate herd centroid and stats
        herd = {
            'id': f'H-{cluster_id:03d}',
            'lat': float(np.mean(cluster_coords[:, 0])),
            'lng': float(np.mean(cluster_coords[:, 1])),
            'count': len(cluster_detections),
            'confidence': float(np.mean([d['confidence'] for d in cluster_detections])),
            'detections': cluster_detections
        }

        herds.append(herd)

    logger.info(f"Clustered {len(detections)} cows into {len(herds)} herds")

    return herds
