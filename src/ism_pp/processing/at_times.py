"""In situ soil moisture at given times, for example satellite overpass times.

Two methods:

``nearest``
    The observation closest in time, within ``tolerance``. At station level this
    is the station's closest valid value. At site level it is the mean of the
    stations at the closest logger timestamp at which at least one station has a
    valid value, so all stations in the site value share one timestamp. This is
    the rule used at the SMAP core validation sites ("the in situ observation
    closest to the overpass time is used", Colliander et al., 2017).

``window``
    The mean of the observations within a window centred on the time (total
    width ``window``). At site level, the station window means are averaged so
    each station counts equally.

A time with no observation inside the tolerance or window is returned with a
missing value, so coverage stays visible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

OUTPUT_COLUMNS = [
    "site_id",
    "time_utc",
    "level",
    "station_id",
    "vwc",
    "insitu_time_utc",
    "offset_minutes",
    "n_obs",
    "n_stations_valid",
    "vwc_std_across_stations",
]


def _wide(records: pd.DataFrame, site_id: str) -> pd.DataFrame:
    site = records[records["site_id"] == site_id]
    wide = site.pivot(index="timestamp_utc", columns="station_id", values="vwc")
    order = list(pd.unique(site["station_id"]))
    wide = wide[order].sort_index()
    wide.index = pd.DatetimeIndex(wide.index).as_unit("ns")
    return wide


def _nearest(targets: pd.DataFrame, series: pd.DataFrame, tolerance: pd.Timedelta) -> pd.DataFrame:
    """merge_asof of sorted targets onto a series with a ``insitu_time_utc`` column."""
    if series.empty:
        out = targets.copy()
        for column in series.columns:
            out[column] = np.nan
        out["insitu_time_utc"] = pd.NaT
        return out
    return pd.merge_asof(
        targets,
        series,
        left_on="time_utc",
        right_on="insitu_time_utc",
        direction="nearest",
        tolerance=tolerance,
    )


def values_at_times(
    records: pd.DataFrame,
    times: pd.DataFrame,
    *,
    method: str = "nearest",
    tolerance: str | pd.Timedelta = "15min",
    window: str | pd.Timedelta = "30min",
) -> pd.DataFrame:
    """Return in situ water content at each (``site_id``, ``time_utc``) in ``times``.

    The result has one row per requested time for the site (``level="site"``)
    and one per station (``level="station"``).
    """
    if method not in {"nearest", "window"}:
        raise ValueError("method must be 'nearest' or 'window'")
    tolerance = pd.Timedelta(tolerance)
    half = pd.Timedelta(window) / 2

    requested = times[["site_id", "time_utc"]].dropna().drop_duplicates()
    requested = requested.assign(
        time_utc=pd.to_datetime(requested["time_utc"], utc=True).dt.as_unit("ns")
    )
    parts = []
    for site_id in pd.unique(requested["site_id"]):
        targets = (
            requested[requested["site_id"] == site_id]
            .sort_values("time_utc")
            .reset_index(drop=True)
        )
        if site_id not in set(records["site_id"]):
            empty = targets.assign(level="site", station_id="", vwc=np.nan)
            parts.append(empty)
            continue
        wide = _wide(records, site_id)
        stations = list(wide.columns)
        if method == "nearest":
            parts.extend(_nearest_site(targets, wide, stations, tolerance))
        else:
            parts.extend(_window_site(targets, wide, stations, half))

    if not parts:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    out = pd.concat(parts, ignore_index=True)
    for column in OUTPUT_COLUMNS:
        if column not in out:
            out[column] = np.nan
    for column in ("n_obs", "n_stations_valid"):
        out[column] = out[column].fillna(0).astype(int)
    out["level_order"] = out["level"].map({"site": 0, "station": 1})
    out = out.sort_values(["site_id", "time_utc", "level_order", "station_id"], kind="mergesort")
    return out[OUTPUT_COLUMNS].reset_index(drop=True)


def _nearest_site(targets, wide, stations, tolerance):
    index = wide.index.to_series(name="insitu_time_utc").reset_index(drop=True)
    site_series = pd.DataFrame(
        {
            "insitu_time_utc": index,
            "vwc": wide.mean(axis=1, skipna=True).to_numpy(),
            "vwc_std_across_stations": wide.std(axis=1, ddof=0, skipna=True).to_numpy(),
            "n_stations_valid": wide.notna().sum(axis=1).to_numpy(),
        }
    ).dropna(subset=["vwc"])
    site = _nearest(targets, site_series, tolerance)
    site["level"] = "site"
    site["station_id"] = ""
    site["n_obs"] = site["n_stations_valid"]
    parts = [site]
    for station in stations:
        series = pd.DataFrame(
            {"insitu_time_utc": index, "vwc": wide[station].to_numpy()}
        ).dropna(subset=["vwc"])
        rows = _nearest(targets, series, tolerance)
        rows["level"] = "station"
        rows["station_id"] = station
        rows["n_obs"] = rows["vwc"].notna().astype(int)
        rows["n_stations_valid"] = rows["n_obs"]
        parts.append(rows)
    for part in parts:
        part["offset_minutes"] = (
            (part["time_utc"] - part["insitu_time_utc"]).dt.total_seconds().abs() / 60
        )
    return parts


def _window_site(targets, wide, stations, half):
    times = wide.index
    rows = []
    for record in targets.itertuples(index=False):
        lo = times.searchsorted(record.time_utc - half, side="left")
        hi = times.searchsorted(record.time_utc + half, side="right")
        block = wide.iloc[lo:hi]
        means = block.mean(axis=0, skipna=True)
        counts = block.count(axis=0)
        valid = means.dropna()
        rows.append(
            {
                "site_id": record.site_id,
                "time_utc": record.time_utc,
                "level": "site",
                "station_id": "",
                "vwc": valid.mean() if len(valid) else np.nan,
                "n_obs": int(counts.sum()),
                "n_stations_valid": int(len(valid)),
                "vwc_std_across_stations": valid.std(ddof=0) if len(valid) else np.nan,
            }
        )
        for station in stations:
            rows.append(
                {
                    "site_id": record.site_id,
                    "time_utc": record.time_utc,
                    "level": "station",
                    "station_id": station,
                    "vwc": means[station],
                    "n_obs": int(counts[station]),
                    "n_stations_valid": int(pd.notna(means[station])),
                }
            )
    return [pd.DataFrame(rows)]
