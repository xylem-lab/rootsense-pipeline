"""Aggregate standardized five-minute records to a coarser cadence.

Any cadence that is a whole multiple of the five-minute logging interval and
divides a UTC day evenly can be used, for example ``15min``, ``30min``, ``1h``,
``3h``, ``6h`` or ``1D``. Bins start at UTC midnight and are labelled by their
start time.

Two levels are produced:

* station level: the mean of each station's valid values in the bin, with the
  number of values behind it (``*_n_obs``) and their fraction of the number
  expected in a full bin (``*_completeness``);
* site level: the mean of the station means in the bin, so each station counts
  equally, with the station minimum, maximum, population standard deviation and
  the number of contributing stations.

No bin is dropped for being incomplete. Every bin from the first to the last
bin of a site's record is present, including bins with no observations, so a
completeness threshold can be applied afterwards.
"""

from __future__ import annotations

import pandas as pd

from .hobolink import NATIVE_CADENCE, VARIABLES

DAY = pd.Timedelta(days=1)

STATION_DECIMALS = {
    "vwc_mean": 6,
    "vwc_completeness": 6,
    "soil_temperature_mean": 4,
    "soil_temperature_completeness": 6,
}
SITE_DECIMALS = {
    "vwc_mean": 6,
    "vwc_min": 6,
    "vwc_max": 6,
    "vwc_std": 6,
    "soil_temperature_mean": 4,
    "soil_temperature_min": 4,
    "soil_temperature_max": 4,
    "soil_temperature_std": 4,
}


def check_cadence(cadence: str | pd.Timedelta, native: pd.Timedelta = NATIVE_CADENCE) -> pd.Timedelta:
    """Return the cadence as a Timedelta, or raise if bins would not align."""
    try:
        step = pd.Timedelta(cadence)
    except ValueError as exc:
        raise ValueError(f"Cannot read cadence {cadence!r}; use e.g. 15min, 1h, 1D") from exc
    if step < native or step % native != pd.Timedelta(0):
        raise ValueError(f"Cadence {cadence!r} must be a whole multiple of {native}")
    if step > DAY or DAY % step != pd.Timedelta(0):
        raise ValueError(f"Cadence {cadence!r} must divide one day evenly (at most 1D)")
    return step


def cadence_label(cadence: str | pd.Timedelta) -> str:
    """File label for a cadence: ``daily`` for one day, else e.g. ``1h`` or ``30min``."""
    step = check_cadence(cadence)
    if step == DAY:
        return "daily"
    minutes = int(step / pd.Timedelta(minutes=1))
    return f"{minutes // 60}h" if minutes % 60 == 0 else f"{minutes}min"


def time_column(cadence: str | pd.Timedelta) -> str:
    """Name of the bin column: ``date_utc`` for daily bins, else ``period_start_utc``."""
    return "date_utc" if check_cadence(cadence) == DAY else "period_start_utc"


def resample_stations(records: pd.DataFrame, cadence: str | pd.Timedelta = "1D") -> pd.DataFrame:
    """Aggregate a five-minute table to one row per station and bin.

    ``records`` has columns ``timestamp_utc`` (timezone-aware), ``site_id``,
    ``station_id``, ``vwc`` and, optionally, ``soil_temperature``.
    """
    step = check_cadence(cadence)
    expected = step / NATIVE_CADENCE
    daily = step == DAY
    variables = [v for v in VARIABLES if v in records.columns]

    parts = []
    for site_id in pd.unique(records["site_id"]):
        site = records[records["site_id"] == site_id]
        bins = site["timestamp_utc"].dt.floor(step)
        calendar = pd.date_range(bins.min(), bins.max(), freq=step)
        for station_id in pd.unique(site["station_id"]):
            mask = site["station_id"] == station_id
            groups = site.loc[mask, variables].groupby(bins[mask])
            table = pd.DataFrame(index=calendar)
            for variable in variables:
                table[f"{variable}_mean"] = groups[variable].mean().reindex(calendar)
                table[f"{variable}_n_obs"] = (
                    groups[variable].count().reindex(calendar).fillna(0).astype(int)
                )
            for variable in variables:
                table[f"{variable}_completeness"] = table[f"{variable}_n_obs"] / expected
            table.insert(0, "station_id", station_id)
            table.insert(0, "site_id", site_id)
            if daily:
                table.insert(0, "date_utc", calendar.strftime("%Y-%m-%d"))
            else:
                table.insert(0, "period_start_utc", calendar)
            parts.append(table.reset_index(drop=True))

    columns = [("date_utc" if daily else "period_start_utc"), "site_id", "station_id"]
    for variable in variables:
        columns += [f"{variable}_mean", f"{variable}_n_obs", f"{variable}_completeness"]
    if not parts:
        return pd.DataFrame(columns=columns)
    return pd.concat(parts, ignore_index=True)[columns]


def site_means(station_table: pd.DataFrame) -> pd.DataFrame:
    """Combine station bins into site bins, each reporting station weighted equally.

    The statistics are taken across the station columns of each bin (row-wise),
    which gives exactly the same floating-point results as averaging each bin's
    station values on their own.
    """
    time_col = "date_utc" if "date_utc" in station_table else "period_start_utc"
    parts = []
    for site_id in pd.unique(station_table["site_id"]):
        site = station_table[station_table["site_id"] == site_id]
        stations = list(pd.unique(site["station_id"]))
        out = pd.DataFrame(index=pd.Index(sorted(pd.unique(site[time_col])), name=time_col))
        for variable, count in (("vwc", "n_stations"), ("soil_temperature", "n_stations_temperature")):
            column = f"{variable}_mean"
            if column not in site:
                continue
            wide = site.pivot(index=time_col, columns="station_id", values=column)
            wide = wide.reindex(index=out.index, columns=stations)
            out[f"{variable}_mean"] = wide.mean(axis=1, skipna=True)
            out[f"{variable}_min"] = wide.min(axis=1, skipna=True)
            out[f"{variable}_max"] = wide.max(axis=1, skipna=True)
            out[f"{variable}_std"] = wide.std(axis=1, ddof=0, skipna=True)
            out[count] = wide.notna().sum(axis=1).astype(int)
        out = out.reset_index()
        out.insert(1, "site_id", site_id)
        parts.append(out)
    if not parts:
        return pd.DataFrame(columns=[time_col, "site_id", "vwc_mean", "n_stations"])
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["site_id", time_col], kind="mergesort").reset_index(drop=True)
