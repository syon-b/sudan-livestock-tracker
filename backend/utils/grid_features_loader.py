"""
Efficient spatial grid features loader with KDTree for nearest neighbor search

Loads grid_features.csv once at startup and provides fast spatial lookup
for cattle detection coordinates.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import logging

try:
    from sklearn.neighbors import KDTree
    KDTREE_AVAILABLE = True
except ImportError:
    KDTREE_AVAILABLE = False
    logging.warning("sklearn not available. KDTree search disabled.")

logger = logging.getLogger(__name__)


class GridFeaturesLoader:
    """
    Loads and indexes grid features for efficient spatial lookup

    Uses KDTree for O(log n) nearest neighbor search instead of O(n) linear search.
    """

    def __init__(self, grid_features_path: str):
        """
        Initialize grid features loader

        Args:
            grid_features_path: Path to grid_features.csv file
        """
        self.grid_features_path = grid_features_path
        self.df = None
        self.kdtree = None
        self.coords_array = None
        self.is_loaded = False

    def load(self) -> bool:
        """
        Load grid features and build KDTree index

        Returns:
            True if loaded successfully, False otherwise
        """
        if self.is_loaded:
            logger.info("Grid features already loaded")
            return True

        try:
            grid_path = Path(self.grid_features_path)

            if not grid_path.exists():
                logger.error(f"Grid features file not found: {self.grid_features_path}")
                return False

            # Load CSV
            logger.info(f"Loading grid features from {self.grid_features_path}")
            self.df = pd.read_csv(grid_path)

            # Validate required columns
            required_cols = ['cell_id', 'lat', 'lon', 'ndvi_recent', 'water_distance_km']
            missing_cols = [col for col in required_cols if col not in self.df.columns]

            if missing_cols:
                logger.error(f"Missing required columns: {missing_cols}")
                logger.info(f"Available columns: {list(self.df.columns)}")
                return False

            # Extract coordinates for KDTree
            self.coords_array = self.df[['lat', 'lon']].values

            # Build KDTree for efficient spatial search
            if KDTREE_AVAILABLE:
                logger.info("Building KDTree index for spatial search...")
                self.kdtree = KDTree(self.coords_array, metric='euclidean')
                logger.info(f"✓ KDTree built with {len(self.coords_array)} cells")
            else:
                logger.warning("KDTree not available, will use slower linear search")

            self.is_loaded = True

            # Log statistics
            logger.info(f"✓ Grid features loaded successfully")
            logger.info(f"  Total cells: {len(self.df)}")
            logger.info(f"  Lat range: {self.df['lat'].min():.4f} to {self.df['lat'].max():.4f}")
            logger.info(f"  Lon range: {self.df['lon'].min():.4f} to {self.df['lon'].max():.4f}")
            logger.info(f"  NDVI range: {self.df['ndvi_recent'].min():.4f} to {self.df['ndvi_recent'].max():.4f}")
            logger.info(f"  Water distance range: {self.df['water_distance_km'].min():.2f} to {self.df['water_distance_km'].max():.2f} km")

            return True

        except Exception as e:
            logger.error(f"Error loading grid features: {e}")
            logger.exception("Full error:")
            return False

    def find_nearest_cell(self, lat: float, lon: float) -> Optional[Dict]:
        """
        Find nearest grid cell for given coordinates

        Args:
            lat: Latitude
            lon: Longitude

        Returns:
            Dict with cell data or None if not found
        """
        if not self.is_loaded:
            logger.error("Grid features not loaded. Call load() first.")
            return None

        try:
            query_point = np.array([[lat, lon]])

            if self.kdtree is not None:
                # Use KDTree for fast O(log n) search
                dist, ind = self.kdtree.query(query_point, k=1)
                nearest_idx = ind[0][0]
                distance = dist[0][0]
            else:
                # Fallback to linear search O(n)
                distances = np.sqrt(
                    (self.coords_array[:, 0] - lat)**2 +
                    (self.coords_array[:, 1] - lon)**2
                )
                nearest_idx = np.argmin(distances)
                distance = distances[nearest_idx]

            # Get cell data
            cell_data = self.df.iloc[nearest_idx].to_dict()
            cell_data['search_distance_degrees'] = float(distance)

            return cell_data

        except Exception as e:
            logger.error(f"Error finding nearest cell for ({lat}, {lon}): {e}")
            return None

    def find_nearest_cells_batch(self, coordinates: List[Tuple[float, float]]) -> List[Optional[Dict]]:
        """
        Find nearest cells for multiple coordinates (batch processing)

        Args:
            coordinates: List of (lat, lon) tuples

        Returns:
            List of cell data dicts (same order as input)
        """
        if not self.is_loaded:
            logger.error("Grid features not loaded. Call load() first.")
            return [None] * len(coordinates)

        results = []

        try:
            if self.kdtree is not None and len(coordinates) > 0:
                # Batch query with KDTree (more efficient)
                query_points = np.array(coordinates)
                distances, indices = self.kdtree.query(query_points, k=1)

                for i, (dist, idx) in enumerate(zip(distances, indices)):
                    nearest_idx = idx[0]
                    distance = dist[0]

                    cell_data = self.df.iloc[nearest_idx].to_dict()
                    cell_data['search_distance_degrees'] = float(distance)
                    results.append(cell_data)
            else:
                # Fallback to individual searches
                for lat, lon in coordinates:
                    results.append(self.find_nearest_cell(lat, lon))

        except Exception as e:
            logger.error(f"Error in batch search: {e}")
            results = [None] * len(coordinates)

        return results

    def get_cell_by_id(self, cell_id: int) -> Optional[Dict]:
        """
        Get cell data by cell_id

        Args:
            cell_id: Cell ID

        Returns:
            Cell data dict or None
        """
        if not self.is_loaded:
            logger.error("Grid features not loaded. Call load() first.")
            return None

        try:
            row = self.df[self.df['cell_id'] == cell_id]
            if len(row) == 0:
                return None
            return row.iloc[0].to_dict()
        except Exception as e:
            logger.error(f"Error getting cell {cell_id}: {e}")
            return None

    def get_statistics(self) -> Dict:
        """Get grid statistics"""
        if not self.is_loaded:
            return {}

        return {
            'total_cells': len(self.df),
            'lat_range': {
                'min': float(self.df['lat'].min()),
                'max': float(self.df['lat'].max())
            },
            'lon_range': {
                'min': float(self.df['lon'].min()),
                'max': float(self.df['lon'].max())
            },
            'ndvi_range': {
                'min': float(self.df['ndvi_recent'].min()),
                'max': float(self.df['ndvi_recent'].max()),
                'mean': float(self.df['ndvi_recent'].mean())
            },
            'water_distance_range': {
                'min': float(self.df['water_distance_km'].min()),
                'max': float(self.df['water_distance_km'].max()),
                'mean': float(self.df['water_distance_km'].mean())
            }
        }


# Global instance (singleton)
# Import config to get the correct path
from pathlib import Path
import os

# Determine grid features path
# First try to get from environment/config
try:
    from config import settings
    _grid_path = settings.GRID_FEATURES_PATH
except:
    # Fallback to relative path
    _grid_path = os.getenv("GRID_FEATURES_PATH", "backend/data/grid_features.csv")

# Make path absolute if it's relative
if not Path(_grid_path).is_absolute():
    # Try to find project root
    current_file = Path(__file__).resolve()
    backend_dir = current_file.parent.parent  # Go up to backend/
    project_root = backend_dir.parent  # Go up to project root

    # If running from backend/, the path should be data/grid_features.csv
    # If running from project root, the path should be backend/data/grid_features.csv
    if Path("data/grid_features.csv").exists():
        _grid_path = "data/grid_features.csv"
    elif (backend_dir / "data/grid_features.csv").exists():
        _grid_path = str(backend_dir / "data/grid_features.csv")
    elif (project_root / _grid_path).exists():
        _grid_path = str(project_root / _grid_path)

grid_features_loader = GridFeaturesLoader(grid_features_path=_grid_path)


if __name__ == "__main__":
    # Test the loader
    logging.basicConfig(level=logging.INFO)

    loader = GridFeaturesLoader("backend/data/grid_features.csv")

    if loader.load():
        print("\n✓ Grid features loaded successfully!")

        # Test single lookup
        test_lat, test_lon = 13.1833, 30.2167
        print(f"\nTesting single lookup at ({test_lat}, {test_lon}):")
        cell = loader.find_nearest_cell(test_lat, test_lon)
        if cell:
            print(f"  Nearest cell_id: {cell['cell_id']}")
            print(f"  Cell coordinates: ({cell['lat']:.4f}, {cell['lon']:.4f})")
            print(f"  NDVI: {cell['ndvi_recent']:.4f}")
            print(f"  Water distance: {cell['water_distance_km']:.2f} km")
            print(f"  Search distance: {cell['search_distance_degrees']:.6f} degrees")

        # Test batch lookup
        test_coords = [
            (13.15, 30.18),
            (13.22, 30.25),
            (13.10, 30.30)
        ]
        print(f"\nTesting batch lookup for {len(test_coords)} coordinates:")
        cells = loader.find_nearest_cells_batch(test_coords)
        for i, cell in enumerate(cells):
            if cell:
                print(f"  {i+1}. cell_id={cell['cell_id']}, ndvi={cell['ndvi_recent']:.4f}")

        # Statistics
        print("\nGrid statistics:")
        stats = loader.get_statistics()
        print(f"  Total cells: {stats['total_cells']}")
        print(f"  NDVI mean: {stats['ndvi_range']['mean']:.4f}")
        print(f"  Water distance mean: {stats['water_distance_range']['mean']:.2f} km")
