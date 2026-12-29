"""Comparison of processed in situ records with satellite soil moisture.

Works with any product that can be read into an acquisitions table
(``satellite.read_satellite``): SMAP/Sentinel-1, NISAR or a generic CSV.
"""

from .collocation import daily_matchups, insitu_daily, overpass_matchups
from .metrics import difference_metrics, summarize
from .satellite import READERS, daily_satellite, read_satellite

__all__ = [
    "READERS",
    "daily_matchups",
    "daily_satellite",
    "difference_metrics",
    "insitu_daily",
    "overpass_matchups",
    "read_satellite",
    "summarize",
]
