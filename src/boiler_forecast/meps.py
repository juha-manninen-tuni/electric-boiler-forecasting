"""Temperature forecasts of MET Norway's MEPS weather model, as saved by
scripts/fetch_meps_temperature.py."""

import numpy as np

EARTH_RADIUS_KM = 6371


def parse_grid(text: str) -> np.ndarray:
    """Parse the OPeNDAP text of a 2-D array (`latitude` or `longitude`, in
    degrees) into an array with the dimensions (y, x).

    Each row of the array is one line: `[<y index>], <value>, <value>, ...`.
    """
    rows = [line.split(",")[1:] for line in text.splitlines() if line.startswith("[")]
    return np.array(rows, dtype=float)


def nearest_grid_point(
    latitudes: np.ndarray, longitudes: np.ndarray, latitude: float, longitude: float
) -> tuple[int, int, float]:
    """Return the indices y and x of the grid point nearest to a place, and its
    great-circle distance in km (haversine formula). Coordinates are in degrees."""
    lat1, lon1 = np.radians(latitudes), np.radians(longitudes)
    lat2, lon2 = np.radians(latitude), np.radians(longitude)
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    distances = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))
    y, x = np.unravel_index(distances.argmin(), distances.shape)
    return int(y), int(x), float(distances[y, x])
