"""Read satellite soil moisture time series into one table of acquisitions.

Every reader returns one row per site, resolution and acquisition time, with
these columns:

    site_id, product, resolution, acquisition_utc, sm, recommended,
    n_source_records, fields, qual_flag, surface_flag, granule

``recommended`` is True or False when the product carries a quality
recommendation and missing when it does not. Acquisitions without a soil
moisture value are dropped.

Readers
-------
``smap-sen1``
    The sensor-cell table written by ``smap-sen1 timeseries``
    (``smap_sen1_gid_timeseries.csv``). Each SPL2SMAP_S granule holds two
    fields: the a.m. field and the ``_apm`` field, which holds the retrieval
    nearest 6 a.m. or 6 p.m. When the a.m. pass is the nearer one the two
    fields hold the same acquisition. Records that share an acquisition time
    are therefore reduced to one acquisition, so a duplicated field cannot
    count twice. The legacy ``mean`` rows are ignored.
``nisar``
    The table written by ``nisar_pipeline.extract_timeseries``
    (``nisar_sm_timeseries.csv``): one row per SME2 granule at 200 m.
``generic``
    Any CSV with a site, a UTC time and a soil moisture column, and optionally
    ``resolution``, ``recommended`` and ``qual_flag``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd

ACQUISITION_COLUMNS = [
    "site_id",
    "product",
    "resolution",
    "acquisition_utc",
    "sm",
    "recommended",
    "n_source_records",
    "fields",
    "qual_flag",
    "surface_flag",
    "granule",
]


def _identity(name: str) -> str:
    return name


def _require(frame: pd.DataFrame, columns: set[str], path: Path) -> None:
    missing = columns.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")


def _as_bool(values: pd.Series) -> pd.Series:
    """Read True/False text while keeping missing values missing."""
    if values.dtype == bool:
        return values.astype("boolean")
    mapped = values.astype("string").str.strip().str.lower().map(
        {"true": True, "false": False, "1": True, "0": False}
    )
    return mapped.astype("boolean")


def _all_or_missing(values: pd.Series):
    valid = values.dropna()
    return bool(valid.all()) if not valid.empty else pd.NA


def _union(values: pd.Series) -> str:
    """Join the distinct parts of semicolon-separated text values."""
    parts: set[str] = set()
    for value in values.dropna():
        parts.update(part for part in str(value).split(";") if part)
    return ";".join(sorted(parts))


def _union_flags(values: pd.Series) -> str:
    """Join distinct integer flag values."""
    flags: set[int] = set()
    for value in values.dropna():
        for part in str(value).split(";"):
            try:
                flags.add(int(float(part)))
            except ValueError:
                continue
    return ";".join(str(flag) for flag in sorted(flags))


def _finish(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame[ACQUISITION_COLUMNS].copy()
    frame["recommended"] = frame["recommended"].astype("boolean")
    frame["acquisition_utc"] = frame["acquisition_utc"].dt.as_unit("ns")
    return frame.sort_values(["site_id", "resolution", "acquisition_utc"]).reset_index(drop=True)


def read_smap_sen1(path: Path | str, canonical: Callable[[str], str] = _identity) -> pd.DataFrame:
    """Read SMAP/Sentinel-1 sensor-cell retrievals as one row per acquisition."""
    path = Path(path)
    frame = pd.read_csv(path, low_memory=False)
    _require(
        frame,
        {"site", "resolution", "overpass", "DateTime", "SoilMoisture_m3m3", "granule"},
        path,
    )
    frame = frame[frame["overpass"].isin(["am", "pm", "apm"])].copy()
    frame["site_id"] = frame["site"].astype(str).map(canonical)
    frame["field"] = frame["overpass"].replace({"pm": "apm"})
    frame["acquisition_utc"] = pd.to_datetime(frame["DateTime"], errors="coerce", utc=True)
    frame["sm"] = pd.to_numeric(frame["SoilMoisture_m3m3"], errors="coerce")
    frame["recommended"] = (
        _as_bool(frame["recommended"])
        if "recommended" in frame
        else pd.Series(pd.NA, index=frame.index, dtype="boolean")
    )
    for column in ("retrieval_qual_flag", "surface_flag", "date_am", "date_pm", "span_hours"):
        if column not in frame:
            frame[column] = pd.NA
    frame["pair_id"] = (
        frame["date_am"].astype("string").fillna("")
        + "|"
        + frame["date_pm"].astype("string").fillna("")
        + "|"
        + frame["span_hours"].astype("string").fillna("")
    )
    frame = frame.dropna(subset=["acquisition_utc"])

    # 1. Mean over the sensor cells of a site within one granule and field.
    granule_keys = ["site_id", "resolution", "field", "granule", "acquisition_utc", "pair_id"]
    per_granule = frame.groupby(granule_keys, as_index=False, dropna=False).agg(
        sm=("sm", "mean"),
        recommended=("recommended", _all_or_missing),
        retrieval_qual_flag=("retrieval_qual_flag", _union_flags),
        surface_flag=("surface_flag", _union_flags),
    )
    # 2. Mean over granules that observed the same scene.
    scene_keys = ["site_id", "resolution", "field", "acquisition_utc", "pair_id"]
    per_scene = per_granule.groupby(scene_keys, as_index=False, dropna=False).agg(
        sm=("sm", "mean"),
        recommended=("recommended", _all_or_missing),
        retrieval_qual_flag=("retrieval_qual_flag", _union_flags),
        surface_flag=("surface_flag", _union_flags),
        granule=("granule", lambda values: ";".join(sorted(values))),
    )
    # 3. One acquisition per time: fields and scenes sharing a time count once.
    per_scene = per_scene[per_scene["sm"].notna()].copy()
    per_scene["recommended"] = per_scene["recommended"].fillna(False).astype(bool)
    acquisitions = per_scene.groupby(
        ["site_id", "resolution", "acquisition_utc"], as_index=False, dropna=False
    ).agg(
        sm=("sm", "mean"),
        recommended=("recommended", "all"),
        n_source_records=("sm", "size"),
        fields=("field", _union),
        qual_flag=("retrieval_qual_flag", _union),
        surface_flag=("surface_flag", _union),
        granule=("granule", _union),
    )
    acquisitions["product"] = "SMAP/Sentinel-1"
    return _finish(acquisitions)


def read_nisar(
    path: Path | str,
    canonical: Callable[[str], str] = _identity,
    sm_column: str = "SoilMoisture_m3m3",
) -> pd.DataFrame:
    """Read NISAR SME2 retrievals at the station point (200 m EASE-Grid 2.0).

    ``sm_column`` can be ``SM_window_mean`` to use the mean of the window around
    the station cell instead of the cell itself. NISAR acquisition times are
    taken from the granule name and are UTC.
    """
    path = Path(path)
    frame = pd.read_csv(path, low_memory=False)
    _require(frame, {"site", "DateTime", sm_column}, path)
    frame["site_id"] = frame["site"].astype(str).map(canonical)
    frame["acquisition_utc"] = pd.to_datetime(frame["DateTime"], errors="coerce", utc=True)
    frame["sm"] = pd.to_numeric(frame[sm_column], errors="coerce")
    frame["qual_flag"] = frame.get("retrievalQualityFlag", pd.Series(pd.NA, index=frame.index))
    frame["granule"] = frame.get("FileName", pd.Series(pd.NA, index=frame.index))
    frame = frame.dropna(subset=["acquisition_utc", "sm"])
    acquisitions = frame.groupby(["site_id", "acquisition_utc"], as_index=False).agg(
        sm=("sm", "mean"),
        n_source_records=("sm", "size"),
        qual_flag=("qual_flag", _union_flags),
        granule=("granule", _union),
    )
    acquisitions["product"] = "NISAR SME2"
    acquisitions["resolution"] = "200m"
    acquisitions["recommended"] = pd.NA
    acquisitions["fields"] = sm_column
    acquisitions["surface_flag"] = ""
    return _finish(acquisitions)


def read_generic(
    path: Path | str,
    canonical: Callable[[str], str] = _identity,
    *,
    site_column: str = "site_id",
    time_column: str = "time_utc",
    sm_column: str = "sm",
    product: str = "satellite",
) -> pd.DataFrame:
    """Read any CSV with a site, a time (UTC) and a soil moisture column."""
    path = Path(path)
    frame = pd.read_csv(path, low_memory=False)
    _require(frame, {site_column, time_column, sm_column}, path)
    frame["site_id"] = frame[site_column].astype(str).map(canonical)
    frame["acquisition_utc"] = pd.to_datetime(frame[time_column], errors="coerce", utc=True)
    frame["sm"] = pd.to_numeric(frame[sm_column], errors="coerce")
    if "resolution" not in frame:
        frame["resolution"] = "native"
    frame["recommended"] = (
        _as_bool(frame["recommended"])
        if "recommended" in frame
        else pd.Series(pd.NA, index=frame.index, dtype="boolean")
    )
    if "qual_flag" not in frame:
        frame["qual_flag"] = pd.NA
    frame = frame.dropna(subset=["acquisition_utc", "sm"])
    acquisitions = frame.groupby(
        ["site_id", "resolution", "acquisition_utc"], as_index=False
    ).agg(
        sm=("sm", "mean"),
        recommended=("recommended", _all_or_missing),
        n_source_records=("sm", "size"),
        qual_flag=("qual_flag", _union_flags),
    )
    acquisitions["product"] = frame["product"].iloc[0] if "product" in frame else product
    acquisitions["fields"] = sm_column
    acquisitions["surface_flag"] = ""
    acquisitions["granule"] = ""
    return _finish(acquisitions)


READERS = {"smap-sen1": read_smap_sen1, "nisar": read_nisar, "generic": read_generic}


def read_satellite(
    path: Path | str,
    product: str,
    canonical: Callable[[str], str] = _identity,
    **options,
) -> pd.DataFrame:
    """Read a satellite table with the reader named by ``product``."""
    try:
        reader = READERS[product]
    except KeyError as exc:
        raise ValueError(f"product must be one of {sorted(READERS)}") from exc
    return reader(path, canonical, **options)


def daily_satellite(acquisitions: pd.DataFrame) -> pd.DataFrame:
    """Average the acquisitions of each UTC calendar day.

    A daily value is recommended only when every acquisition behind it is.
    """
    frame = acquisitions.copy()
    frame["date_utc"] = frame["acquisition_utc"].dt.floor("D").dt.strftime("%Y-%m-%d")
    keys = ["site_id", "product", "resolution", "date_utc"]
    daily = frame.groupby(keys, as_index=False, dropna=False).agg(
        sm=("sm", "mean"),
        sm_std=("sm", lambda values: float(values.std(ddof=0)) if len(values) > 1 else 0.0),
        recommended=("recommended", _all_or_missing),
        n_acquisitions=("sm", "size"),
        n_source_records=("n_source_records", "sum"),
        fields=("fields", _union),
        qual_flag=("qual_flag", _union),
        surface_flag=("surface_flag", _union),
        granule=("granule", _union),
    )
    daily["recommended"] = daily["recommended"].astype("boolean")
    return daily.sort_values(["site_id", "resolution", "date_utc"]).reset_index(drop=True)
