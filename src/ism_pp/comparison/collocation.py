"""Pair satellite acquisitions with processed in situ records.

Two pairing rules:

``daily``
    The satellite acquisitions of a UTC calendar day are averaged, and paired
    with the daily in situ means of the same day: each station's mean of its
    valid five-minute values, and the site mean of those station means with
    each station weighted equally. This is the rule used in the data
    descriptor.

``overpass``
    Each acquisition is paired with the in situ value at its own time, either
    the nearest five-minute observation within a tolerance or the mean over a
    window centred on it (see ``ism_pp.processing.at_times``). Neither side is
    averaged to a day.

Match-ups are returned for the site (``level="site"``) and for each station
(``level="station"``). Only satellite values inside the period of the site's
in situ record are kept; a satellite value inside that period with no in situ
value stays in the table with an empty ``insitu_sm`` so coverage is visible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..processing.aggregate import resample_stations, site_means
from ..processing.at_times import values_at_times
from .satellite import daily_satellite

MATCHUP_COLUMNS = [
    "site_id",
    "product",
    "resolution",
    "pairing",
    "insitu_method",
    "date_utc",
    "acquisition_utc",
    "satellite_sm",
    "satellite_std",
    "n_acquisitions",
    "n_source_records",
    "fields",
    "recommended",
    "qual_flag",
    "surface_flag",
    "granule",
    "level",
    "station_id",
    "insitu_sm",
    "insitu_time_utc",
    "offset_minutes",
    "insitu_std_across_stations",
    "n_insitu_obs",
    "n_stations_valid",
]


def _finish(frame: pd.DataFrame) -> pd.DataFrame:
    for column in MATCHUP_COLUMNS:
        if column not in frame:
            frame[column] = np.nan
    frame["level_order"] = frame["level"].map({"site": 0, "station": 1})
    frame = frame.sort_values(
        ["site_id", "resolution", "level_order", "station_id", "date_utc", "acquisition_utc"],
        kind="mergesort",
    )
    return frame[MATCHUP_COLUMNS].reset_index(drop=True)


def insitu_daily(records: pd.DataFrame, min_completeness: float = 0.0) -> pd.DataFrame:
    """Daily in situ values in long form: one site row and one row per station per day.

    Station days whose completeness is below ``min_completeness`` are left out
    of the site mean and reported as missing.
    """
    stations = resample_stations(records, "1D")
    if min_completeness > 0:
        short = stations["vwc_completeness"] < min_completeness
        stations.loc[short, "vwc_mean"] = np.nan
    sites = site_means(stations)
    counted = stations["vwc_n_obs"].where(stations["vwc_mean"].notna(), 0)
    observations = counted.groupby([stations["site_id"], stations["date_utc"]]).sum()
    site_rows = pd.DataFrame(
        {
            "site_id": sites["site_id"],
            "date_utc": sites["date_utc"],
            "level": "site",
            "station_id": "",
            "insitu_sm": sites["vwc_mean"],
            "insitu_std_across_stations": sites["vwc_std"],
            "n_insitu_obs": observations.reindex(
                pd.MultiIndex.from_frame(sites[["site_id", "date_utc"]])
            ).to_numpy(),
            "n_stations_valid": sites["n_stations"],
        }
    )
    station_rows = pd.DataFrame(
        {
            "site_id": stations["site_id"],
            "date_utc": stations["date_utc"],
            "level": "station",
            "station_id": stations["station_id"],
            "insitu_sm": stations["vwc_mean"],
            "insitu_std_across_stations": np.nan,
            "n_insitu_obs": stations["vwc_n_obs"],
            "n_stations_valid": stations["vwc_mean"].notna().astype(int),
        }
    )
    return pd.concat([site_rows, station_rows], ignore_index=True)


def daily_matchups(
    acquisitions: pd.DataFrame, records: pd.DataFrame, *, min_completeness: float = 0.0
) -> pd.DataFrame:
    """Pair daily satellite means with daily in situ means of the same UTC day."""
    satellite = daily_satellite(acquisitions).rename(
        columns={"sm": "satellite_sm", "sm_std": "satellite_std"}
    )
    insitu = insitu_daily(records, min_completeness)
    matched = satellite.merge(insitu, on=["site_id", "date_utc"], how="inner")
    matched["pairing"] = "daily"
    matched["insitu_method"] = "daily_mean"
    matched["acquisition_utc"] = pd.NaT
    matched["insitu_time_utc"] = pd.NaT
    return _finish(matched)


def overpass_matchups(
    acquisitions: pd.DataFrame,
    records: pd.DataFrame,
    *,
    method: str = "nearest",
    tolerance: str = "15min",
    window: str = "30min",
) -> pd.DataFrame:
    """Pair each acquisition with the in situ value at its own time."""
    reach = pd.Timedelta(tolerance) if method == "nearest" else pd.Timedelta(window) / 2
    span = records.groupby("site_id")["timestamp_utc"].agg(["min", "max"])
    satellite = acquisitions[acquisitions["site_id"].isin(span.index)].copy()
    lo = satellite["site_id"].map(span["min"]) - reach
    hi = satellite["site_id"].map(span["max"]) + reach
    satellite = satellite[
        (satellite["acquisition_utc"] >= lo) & (satellite["acquisition_utc"] <= hi)
    ]
    times = satellite[["site_id", "acquisition_utc"]].rename(columns={"acquisition_utc": "time_utc"})
    insitu = values_at_times(records, times, method=method, tolerance=tolerance, window=window)
    insitu = insitu.rename(columns={"time_utc": "acquisition_utc", "vwc": "insitu_sm"})
    insitu = insitu.rename(
        columns={"vwc_std_across_stations": "insitu_std_across_stations", "n_obs": "n_insitu_obs"}
    )
    matched = satellite.rename(columns={"sm": "satellite_sm"}).merge(
        insitu, on=["site_id", "acquisition_utc"], how="inner"
    )
    matched["pairing"] = "overpass"
    matched["insitu_method"] = method
    matched["date_utc"] = matched["acquisition_utc"].dt.strftime("%Y-%m-%d")
    matched["satellite_std"] = 0.0
    matched["n_acquisitions"] = 1
    return _finish(matched)
