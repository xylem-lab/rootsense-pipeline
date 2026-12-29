"""Read HOBOlink station exports (Onset RXW-T11 soil moisture and temperature probes).

An export has a ``Line#`` column, a ``Date`` column with a UTC offset, and two
columns per probe whose headers carry the logger and probe serials, for example
``Water Content (RXW-T11 22225698:22226358-1),m3/m3,22225698-KEN``. Columns are
assigned to stations by these serials, using ``stations.csv``, never by column
position or by a site tag in the header.

The only changes made to the values are:

1. timestamps are parsed to UTC;
2. non-numeric entries (the literal ``ERROR``) become missing, and when a probe
   writes ``ERROR`` for water content the temperature of the same record is
   also set to missing, because the export fills it with 0;
3. when exports overlap, duplicate timestamps keep the last record.

Nothing is interpolated, gap-filled or screened.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

COLUMN_RE = re.compile(r"^(Water Content|Temperature) \(RXW-T11 (\d+):(\d+)-(\d)\)")
DATE_FORMAT = "%y-%m-%d %H:%M:%S %z"
NATIVE_CADENCE = pd.Timedelta(minutes=5)
VARIABLES = ("vwc", "soil_temperature")


def read_export(path: Path, site_stations: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return one row per recorded timestamp, with one column per station and variable.

    Columns are ``timestamp``, ``source_file``, ``source_line`` and
    ``vwc|<station_id>`` / ``soil_temperature|<station_id>``. The second value
    is an audit of the non-numeric entries found.
    """
    path = Path(path)
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if "Date" not in raw.columns:
        raise ValueError(f"{path.name}: no 'Date' column")

    columns = {}
    unmapped = []
    for column in raw.columns:
        match = COLUMN_RE.match(column)
        if not match:
            continue
        variable, logger, probe, _ = match.groups()
        hit = site_stations[
            (site_stations.probe_serial == probe) & (site_stations.logger_serial == logger)
        ]
        if hit.empty:
            unmapped.append(column)
            continue
        key = "vwc" if variable == "Water Content" else "soil_temperature"
        columns[(hit.station_id.iloc[0], key)] = column
    if unmapped:
        raise ValueError(f"{path.name}: probe columns not in stations.csv: {unmapped}")
    for station in site_stations.station_id:
        for key in VARIABLES:
            if (station, key) not in columns:
                raise ValueError(f"{path.name}: no {key} column for station {station}")

    ts = pd.to_datetime(raw["Date"], format=DATE_FORMAT, utc=True, errors="coerce")
    if ts.isna().any():
        bad = raw.loc[ts.isna(), "Date"].head().tolist()
        raise ValueError(f"{path.name}: unparseable timestamps, e.g. {bad}")

    out = pd.DataFrame(
        {
            "timestamp": ts,
            "source_file": path.name,
            "source_line": (
                raw["Line#"].astype(int) if "Line#" in raw else np.arange(1, len(raw) + 1)
            ),
        }
    )
    audit = {}
    for station in site_stations.station_id:
        wc_text = raw[columns[(station, "vwc")]].str.strip()
        t_text = raw[columns[(station, "soil_temperature")]].str.strip()
        wc = pd.to_numeric(wc_text, errors="coerce")
        temp = pd.to_numeric(t_text, errors="coerce")
        wc_error = wc_text.ne("") & wc.isna()
        temp_error = t_text.ne("") & temp.isna()
        temp_blanked = wc_error & temp.notna()
        temp = temp.mask(wc_error)
        out[f"vwc|{station}"] = wc
        out[f"soil_temperature|{station}"] = temp
        audit[station] = {
            "vwc_non_numeric": {k: int(v) for k, v in wc_text[wc_error].value_counts().items()},
            "temperature_non_numeric": {
                k: int(v) for k, v in t_text[temp_error].value_counts().items()
            },
            "temperature_blanked_on_vwc_error": int(temp_blanked.sum()),
            "temperature_blanked_values": sorted(set(t_text[temp_blanked])),
        }
    return out, audit


def read_site(
    site_id: str,
    files: list[Path],
    site_stations: pd.DataFrame,
    cadence: pd.Timedelta = NATIVE_CADENCE,
) -> tuple[pd.DataFrame, dict]:
    """Read and merge every export of one site.

    Exports are concatenated in the given order and sorted stably by time, so
    for a duplicated timestamp the record of the later export is kept.
    Timestamps off the logging grid raise an error rather than being moved.
    """
    if not files:
        raise ValueError(f"{site_id}: no export files listed in exports.csv")
    frames, audits = [], {}
    for path in files:
        frame, audit = read_export(path, site_stations)
        frames.append(frame)
        audits[Path(path).name] = audit
    data = pd.concat(frames, ignore_index=True)
    n_before = len(data)
    data = data.sort_values("timestamp", kind="mergesort")
    data = data.drop_duplicates(subset="timestamp", keep="last").reset_index(drop=True)
    since_midnight = data.timestamp - data.timestamp.dt.floor("D")
    off_grid = (since_midnight % cadence) != pd.Timedelta(0)
    if off_grid.any():
        raise ValueError(
            f"{site_id}: {int(off_grid.sum())} timestamps are off the {cadence} logging grid"
        )
    return data, {"files": audits, "duplicates_removed": n_before - len(data)}
