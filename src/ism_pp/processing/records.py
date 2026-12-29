"""Build the standardized five-minute table and the gap logs from one site's exports."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .hobolink import NATIVE_CADENCE

MIN_EVENT = pd.Timedelta(hours=1)  # shortest gap listed in the maintenance log


def to_long(site_id: str, data: pd.DataFrame, station_ids) -> pd.DataFrame:
    """One row per station and recorded timestamp, with the source file and line."""
    parts = []
    for station in station_ids:
        parts.append(
            pd.DataFrame(
                {
                    "timestamp_utc": data.timestamp,
                    "site_id": site_id,
                    "station_id": station,
                    "vwc": data[f"vwc|{station}"],
                    "soil_temperature": data[f"soil_temperature|{station}"],
                    "source_file": data.source_file,
                    "source_line": data.source_line,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def logger_gaps(
    site_id: str,
    data: pd.DataFrame,
    cadence: pd.Timedelta = NATIVE_CADENCE,
    min_event: pd.Timedelta = MIN_EVENT,
) -> list[dict]:
    """Periods of at least ``min_event`` with no record from the site logger."""
    ts = data.timestamp
    step = ts.diff()
    rows = []
    for i in np.flatnonzero((step > cadence).to_numpy()):
        start = ts.iloc[i - 1] + cadence
        end = ts.iloc[i] - cadence
        duration = end - start + cadence
        if duration >= min_event:
            rows.append(
                {
                    "site_id": site_id,
                    "station_id": "",
                    "event_type": "logger_gap",
                    "start_utc": start,
                    "end_utc": end,
                    "duration_hours": duration / pd.Timedelta(hours=1),
                    "n_missing_intervals": int(duration / cadence),
                    "description": "No record from the site logger for any station.",
                    "cause": "not recorded",
                    "source": "derived from station export",
                }
            )
    return rows


def station_no_value(
    site_id: str,
    data: pd.DataFrame,
    station_ids,
    cadence: pd.Timedelta = NATIVE_CADENCE,
    min_event: pd.Timedelta = MIN_EVENT,
) -> list[dict]:
    """Periods of at least ``min_event`` when the logger recorded but a station gave no value."""
    rows = []
    for station in station_ids:
        missing = data[f"vwc|{station}"].isna()
        run_id = (missing != missing.shift()).cumsum()
        for _, idx in data.index[missing].to_series().groupby(run_id[missing]):
            start, end = data.timestamp[idx.iloc[0]], data.timestamp[idx.iloc[-1]]
            if len(idx) * cadence < min_event:
                continue
            rows.append(
                {
                    "site_id": site_id,
                    "station_id": station,
                    "event_type": "station_no_value",
                    "start_utc": start,
                    "end_utc": end,
                    "duration_hours": (end - start + cadence) / pd.Timedelta(hours=1),
                    "n_missing_intervals": int(len(idx)),
                    "description": (
                        "Logger recorded timestamps but the station returned no valid water content."
                    ),
                    "cause": "not recorded",
                    "source": "derived from station export",
                }
            )
    return rows
