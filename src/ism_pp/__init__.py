"""RootSense In-Situ Soil Moisture Processing Pipeline (ism-pp).

The package has two parts that are kept apart on purpose.

``ism_pp.processing``
    Turns station exports into standardized five-minute records and aggregates
    them to any cadence or to given times (for example satellite overpasses).
    It knows nothing about satellites.

``ism_pp.comparison``
    Pairs processed in situ records with a satellite soil moisture time series
    (SMAP/Sentinel-1, NISAR or any CSV) and computes difference statistics.
    It reads the processed records; it never changes them.
"""

__version__ = "0.1.0"
