"""EASE-Grid 2.0 Global (EPSG:6933) cell indices for station positions.

The 200 m, 1 km and 3 km grids share one origin: each 1 km cell holds 5 x 5
cells of 200 m and each 3 km cell holds 15 x 15. The 1 km and 3 km grids are
those of the SMAP/Sentinel-1 product, and the 200 m grid is that of the NISAR
soil moisture product. The constants reproduce the SPL2SMAP_S latitude and
longitude arrays to about 0.2 m (Brodzik et al., 2012).
"""

from __future__ import annotations

import numpy as np

EASE2_GLOBAL_EPSG = 6933
WGS84_EPSG = 4326
MAP_ORIGIN_X = -17367530.44516138  # metres, left edge of column 0
MAP_ORIGIN_Y = 7314540.79258289  # metres, top edge of row 0
CELL_SIZE_1KM = 1000.89502334956  # metres
CELL_SIZES = {"200m": CELL_SIZE_1KM / 5.0, "1km": CELL_SIZE_1KM, "3km": 3.0 * CELL_SIZE_1KM}


def cell_size(resolution: str) -> float:
    try:
        return CELL_SIZES[resolution]
    except KeyError as exc:
        raise ValueError(f"resolution must be one of {list(CELL_SIZES)}") from exc


def ease_cells(latitude: float, longitude: float) -> dict[str, int]:
    """Return the row and column of the cell holding a point, at 200 m, 1 km and 3 km."""
    from pyproj import Transformer

    transform = Transformer.from_crs(WGS84_EPSG, EASE2_GLOBAL_EPSG, always_xy=True)
    x, y = transform.transform(longitude, latitude)
    cells = {}
    for resolution in ("200m", "1km", "3km"):
        size = cell_size(resolution)
        cells[f"ease2_{resolution}_row"] = int(np.floor((MAP_ORIGIN_Y - y) / size))
        cells[f"ease2_{resolution}_col"] = int(np.floor((x - MAP_ORIGIN_X) / size))
    return cells
