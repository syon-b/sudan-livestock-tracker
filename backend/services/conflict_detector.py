import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import nearest_points
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)

def detect_conflicts(
    herd_predictions: List[Dict],
    risk_threshold: float = 0.5,
    proximity_meters: float = 500
) -> List[Dict[str, Any]]:
    """
    Find areas where herd paths will intersect

    Args:
        herd_predictions: List of predictions for each herd
        risk_threshold: Minimum confidence to consider a path
        proximity_meters: Distance to consider a conflict

    Returns:
        List of conflict zones with coordinates and risk scores
    """
    conflicts = []

    # Compare all pairs of herds
    for i in range(len(herd_predictions)):
        for j in range(i + 1, len(herd_predictions)):
            herd_a = herd_predictions[i]
            herd_b = herd_predictions[j]

            # Create LineStrings from paths
            path_a_coords = [
                (p['lng'], p['lat']) for p in herd_a['predictions']
                if p['confidence'] >= risk_threshold
            ]
            path_b_coords = [
                (p['lng'], p['lat']) for p in herd_b['predictions']
                if p['confidence'] >= risk_threshold
            ]

            if len(path_a_coords) < 2 or len(path_b_coords) < 2:
                continue

            path_a = LineString(path_a_coords)
            path_b = LineString(path_b_coords)

            # Calculate distance between paths
            distance = path_a.distance(path_b)
            distance_meters = distance * 111000  # Rough conversion to meters

            # Check if paths are close enough for a conflict
            if distance_meters < proximity_meters:
                # Find closest points
                nearest_a, nearest_b = nearest_points(path_a, path_b)

                # Calculate risk score
                time_until = estimate_convergence_time(herd_a, herd_b)
                herd_sizes = herd_a.get('count', 50) + herd_b.get('count', 50)
                risk_score = calculate_risk_score(distance_meters, time_until, herd_sizes)

                conflict = {
                    'lat': float(nearest_a.y),
                    'lng': float(nearest_a.x),
                    'herd_ids': [herd_a['herd_id'], herd_b['herd_id']],
                    'herd_count': 2,
                    'risk_score': risk_score,
                    'estimated_time': f"{int(time_until)}h",
                    'radius': proximity_meters
                }

                conflicts.append(conflict)

    # Merge nearby conflicts
    conflicts = merge_nearby_conflicts(conflicts, proximity_meters)

    # Sort by risk score
    conflicts = sorted(conflicts, key=lambda x: x['risk_score'], reverse=True)

    logger.info(f"Detected {len(conflicts)} conflict zones")

    return conflicts

def calculate_risk_score(distance_meters: float, time_until_hours: float, total_cattle: int) -> float:
    """
    Calculate conflict risk score (0-10)

    Factors:
    - Closer distance = higher risk
    - Sooner convergence = higher risk
    - More cattle = higher risk
    """
    # Distance score (0-1, closer = higher)
    distance_score = max(0, 1 - distance_meters / 1000)  # Max at 1km

    # Time score (0-1, sooner = higher)
    time_score = max(0, 1 - time_until_hours / 48)  # Within 48h

    # Size score (0-1)
    size_score = min(1, total_cattle / 500)  # Normalize by 500 cattle

    # Weighted combination
    risk = (distance_score * 0.4 + time_score * 0.4 + size_score * 0.2) * 10

    return round(risk, 1)

def estimate_convergence_time(herd_a: Dict, herd_b: Dict) -> float:
    """Estimate when herds will be closest (in hours)"""
    # Simplified: find the time offset where they're closest
    predictions_a = herd_a['predictions']
    predictions_b = herd_b['predictions']

    min_distance = float('inf')
    min_time = 24

    for pred_a in predictions_a:
        for pred_b in predictions_b:
            if pred_a['time_offset_hours'] == pred_b['time_offset_hours']:
                dist = np.sqrt(
                    (pred_a['lat'] - pred_b['lat'])**2 +
                    (pred_a['lng'] - pred_b['lng'])**2
                )
                if dist < min_distance:
                    min_distance = dist
                    min_time = pred_a['time_offset_hours']

    return float(min_time)

def merge_nearby_conflicts(conflicts: List[Dict], proximity_meters: float) -> List[Dict]:
    """Merge conflicts that are very close to each other"""
    if len(conflicts) <= 1:
        return conflicts

    merged = []
    used = set()

    for i, conflict_a in enumerate(conflicts):
        if i in used:
            continue

        # Start a new merged conflict
        merged_conflict = conflict_a.copy()
        merged_conflict['herd_ids'] = list(set(conflict_a['herd_ids']))
        used.add(i)

        # Find nearby conflicts
        for j, conflict_b in enumerate(conflicts[i+1:], start=i+1):
            if j in used:
                continue

            # Calculate distance
            dist = np.sqrt(
                (conflict_a['lat'] - conflict_b['lat'])**2 +
                (conflict_a['lng'] - conflict_b['lng'])**2
            ) * 111000  # To meters

            if dist < proximity_meters / 2:  # Merge if very close
                merged_conflict['herd_ids'].extend(conflict_b['herd_ids'])
                merged_conflict['herd_ids'] = list(set(merged_conflict['herd_ids']))
                merged_conflict['herd_count'] = len(merged_conflict['herd_ids'])
                merged_conflict['risk_score'] = max(
                    merged_conflict['risk_score'],
                    conflict_b['risk_score']
                )
                used.add(j)

        merged.append(merged_conflict)

    return merged
