"""Reading and writing the processed tables.

All times are UTC. In memory they are timezone-aware timestamps; on disk they
are ISO 8601 strings ending in ``Z``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

TS_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def format_times(series: pd.Series) -> pd.Series:
    return series.dt.strftime(TS_FORMAT)


def write_csv(frame: pd.DataFrame, path: Path | str, decimals: dict[str, int] | None = None) -> Path:
    """Write a table with rounded columns, ISO 8601 UTC times and empty missing values."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = frame.copy()
    for column, places in (decimals or {}).items():
        if column in frame:
            frame[column] = frame[column].round(places)
    for column in frame.columns:
        if pd.api.types.is_datetime64_any_dtype(frame[column]):
            frame[column] = format_times(frame[column])
    frame.to_csv(path, index=False, na_rep="", lineterminator="\n")
    return path


def parse_utc(values) -> pd.Series:
    """Parse times to timezone-aware UTC. Times without an offset are taken as UTC."""
    return pd.to_datetime(values, utc=True, errors="coerce")


def read_records(path: Path | str, exclude_flags: int = 0) -> pd.DataFrame:
    """Read a standardized five-minute table (``stations_5min.csv``).

    If the table carries a ``vwc_qc_flag`` column (written by ``ism-pp qc``),
    water content is set to missing wherever ``vwc_qc_flag & exclude_flags``
    is not zero. With the default ``exclude_flags=0`` nothing is masked.
    """
    frame = pd.read_csv(
        path,
        dtype={"site_id": str, "station_id": str, "source_file": str},
        keep_default_na=False,
        na_values=[""],
        low_memory=False,
    )
    missing = {"timestamp_utc", "site_id", "station_id", "vwc"}.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    frame["timestamp_utc"] = parse_utc(frame["timestamp_utc"])
    if frame["timestamp_utc"].isna().any():
        raise ValueError(f"{path} has unparseable timestamps")
    if exclude_flags:
        if "vwc_qc_flag" not in frame:
            raise ValueError(f"{path} has no vwc_qc_flag column; run `ism-pp qc` first")
        flagged = (frame["vwc_qc_flag"].fillna(0).astype(int) & int(exclude_flags)) != 0
        frame.loc[flagged, "vwc"] = float("nan")
    return frame
