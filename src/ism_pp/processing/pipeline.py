"""Process every site of the network from its raw exports.

``process_network`` returns the standardized tables in memory;
``write_processed`` writes them to a folder:

    stations_5min.csv            standardized five-minute records, all stations
    stations_daily.csv           daily station means with observation counts
    sites_daily.csv              daily site means with station spread and counts
    stations_<cadence>.csv       optional, any other cadence (e.g. 1h)
    sites_<cadence>.csv          optional, site means at that cadence
    metadata.csv                 station positions, depth, record span, EASE-Grid 2.0 cells
    metadata/sites.csv           site attributes and record span
    metadata/hardware_inventory.csv
    metadata/maintenance_log.csv logger gaps, station no-value periods, field events
    metadata/data_dictionary.csv
    processing_report.json       non-numeric entries found, duplicates removed, checks
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..io import write_csv
from ..network import Network
from . import aggregate
from .dictionary import data_dictionary
from .ease_grid import ease_cells
from .hobolink import NATIVE_CADENCE, read_site
from .records import logger_gaps, station_no_value, to_long

SENSOR_MODEL = "RXW-T11"
MANUFACTURER = "Onset Computer Corporation"


@dataclass
class Processed:
    """The standardized tables for the whole network."""

    records: pd.DataFrame
    stations_daily: pd.DataFrame
    sites_daily: pd.DataFrame
    metadata: pd.DataFrame
    maintenance_log: pd.DataFrame
    hardware_inventory: pd.DataFrame
    sites: pd.DataFrame
    wide: dict[str, pd.DataFrame]
    audit: dict
    checks: list[str] = field(default_factory=list)
    site_ids: list[str] = field(default_factory=list)


def process_network(network: Network, raw_dir: Path | str) -> Processed:
    """Read every site's exports and build the standardized tables."""
    raw_dir = Path(raw_dir)
    wide, audits = {}, {}
    five, daily, maint, inventory, meta_rows, site_rows = [], [], [], [], [], []
    site_attrs = network.sites.set_index("site_id")

    for site_id in network.site_ids:
        site_stations = network.stations_at(site_id)
        station_ids = list(site_stations.station_id)
        files = network.export_files(site_id, raw_dir)
        data, audit = read_site(site_id, files, site_stations)
        wide[site_id], audits[site_id] = data, audit

        records = to_long(site_id, data, station_ids)
        five.append(records)
        daily.append(aggregate.resample_stations(records, "1D"))
        maint += logger_gaps(site_id, data) + station_no_value(site_id, data, station_ids)

        continuous_start = data.timestamp.iloc[0]
        for event in network.events[network.events.site_id == site_id].itertuples():
            start = pd.Timestamp(event.start_utc)
            end = pd.Timestamp(event.end_utc)
            n_records = int(((data.timestamp >= start) & (data.timestamp <= end)).sum())
            maint.append(
                {
                    "site_id": site_id,
                    "station_id": event.station_id,
                    "event_type": event.event_type,
                    "start_utc": start,
                    "end_utc": end,
                    "duration_hours": (end - start + NATIVE_CADENCE) / pd.Timedelta(hours=1),
                    "n_missing_intervals": "",
                    "description": event.description,
                    "cause": event.event_type.replace("_", " "),
                    "source": event.source,
                }
            )
            if event.event_type == "installation_check":
                if n_records == 0:
                    raise ValueError(f"{site_id}: installation check window holds no records")
                continuous_start = data.timestamp[data.timestamp > end].iloc[0]

        for st in site_stations.itertuples():
            valid = data.timestamp[data[f"vwc|{st.station_id}"].notna()]
            meta_rows.append(
                {
                    "site_id": site_id,
                    "station_id": st.station_id,
                    "country": site_attrs.loc[site_id, "country"],
                    "latitude": st.latitude,
                    "longitude": st.longitude,
                    "depth_cm": int(st.depth_cm) if float(st.depth_cm).is_integer() else st.depth_cm,
                    "orientation": st.orientation,
                    "sensor_model": SENSOR_MODEL,
                    "record_start_utc": valid.iloc[0] if len(valid) else pd.NaT,
                    "record_end_utc": valid.iloc[-1] if len(valid) else pd.NaT,
                    **ease_cells(st.latitude, st.longitude),
                }
            )
            inventory.append(
                {
                    "site_id": site_id,
                    "station_id": st.station_id,
                    "component": "probe",
                    "manufacturer": MANUFACTURER,
                    "model": SENSOR_MODEL,
                    "serial_number": st.probe_serial,
                    "first_record_utc": data.timestamp.iloc[0],
                    "last_record_utc": data.timestamp.iloc[-1],
                }
            )
        logger = network.logger_at(site_id)
        inventory.append(
            {
                "site_id": site_id,
                "station_id": "",
                "component": "logger",
                "manufacturer": MANUFACTURER,
                "model": logger.model,
                "serial_number": logger.logger_serial,
                "first_record_utc": data.timestamp.iloc[0],
                "last_record_utc": data.timestamp.iloc[-1],
            }
        )
        attrs = network.sites[network.sites.site_id == site_id].iloc[0].to_dict()
        site_rows.append(
            {
                "site_id": site_id,
                "country": attrs["country"],
                "site_name": attrs["site_name"],
                "latitude": round(site_stations.latitude.mean(), 6),
                "longitude": round(site_stations.longitude.mean(), 6),
                "logger_latitude": logger.latitude,
                "logger_longitude": logger.longitude,
                "n_stations": len(site_stations),
                "first_record_utc": data.timestamp.iloc[0],
                "continuous_record_start_utc": continuous_start,
                "last_record_utc": data.timestamp.iloc[-1],
                **{
                    k: attrs[k]
                    for k in network.sites.columns
                    if k not in ("site_id", "country", "site_name")
                },
            }
        )

    records = pd.concat(five, ignore_index=True)
    stations_daily = pd.concat(daily, ignore_index=True)
    result = Processed(
        records=records,
        stations_daily=stations_daily,
        sites_daily=aggregate.site_means(stations_daily),
        metadata=pd.DataFrame(meta_rows),
        maintenance_log=(
            pd.DataFrame(maint)
            .sort_values(["site_id", "start_utc", "station_id"])
            .reset_index(drop=True)
        ),
        hardware_inventory=pd.DataFrame(inventory),
        sites=pd.DataFrame(site_rows),
        wide=wide,
        audit=audits,
        site_ids=network.site_ids,
    )
    result.checks = run_checks(result, network)
    return result


def run_checks(result: Processed, network: Network) -> list[str]:
    """Internal consistency checks. Each failure raises; passes are reported."""
    checks = []
    records = result.records
    if records.duplicated(["site_id", "station_id", "timestamp_utc"]).any():
        raise AssertionError("stations_5min has duplicate (site, station, time) rows")
    expected_rows = sum(
        len(data) * len(network.stations_at(site_id)) for site_id, data in result.wide.items()
    )
    if len(records) != expected_rows:
        raise AssertionError("stations_5min row count differs from recorded timestamps x stations")
    checks.append(f"stations_5min rows: {len(records)} (recorded timestamps x stations)")

    # The site daily means must equal those computed along a second, independent
    # path: straight from the wide export frame, as the earlier validation code did.
    for site_id, data in result.wide.items():
        names = list(network.stations_at(site_id).station_id)
        frame = data[["timestamp"] + [f"vwc|{n}" for n in names]].copy()
        frame["day"] = frame["timestamp"].dt.floor("D").dt.strftime("%Y-%m-%d")
        means = frame.groupby("day")[[f"vwc|{n}" for n in names]].mean()
        reference = pd.DataFrame(
            {
                "site_mean": means.mean(axis=1, skipna=True),
                "site_std": means.std(axis=1, ddof=0, skipna=True),
                "n": means.notna().sum(axis=1),
            }
        )
        reference = reference[reference.n > 0]
        ours = result.sites_daily[
            (result.sites_daily.site_id == site_id) & (result.sites_daily.n_stations > 0)
        ].set_index("date_utc")
        if list(ours.index) != list(reference.index):
            raise AssertionError(f"{site_id}: daily site means cover different days")
        diff = np.nanmax(np.abs(ours.vwc_mean.to_numpy() - reference.site_mean.to_numpy()))
        spread = np.nanmax(np.abs(ours.vwc_std.to_numpy() - reference.site_std.to_numpy()))
        if diff > 1e-12 or spread > 1e-12:
            raise AssertionError(f"{site_id}: daily site means differ by {max(diff, spread)}")
        if not (ours.n_stations.to_numpy() == reference.n.to_numpy()).all():
            raise AssertionError(f"{site_id}: daily station counts differ")
        checks.append(
            f"{site_id}: daily site means, std and n_stations match an independent computation "
            f"({len(ours)} days)"
        )
    return checks


def write_processed(
    result: Processed,
    out_dir: Path | str,
    *,
    cadences: tuple[str, ...] = (),
    metadata_dir: Path | str | None = None,
) -> dict[str, Path]:
    """Write the processed tables. ``metadata_dir`` defaults to ``<out_dir>/metadata``."""
    out_dir = Path(out_dir)
    meta_dir = Path(metadata_dir) if metadata_dir else out_dir / "metadata"
    paths = {
        "stations_5min": write_csv(result.records, out_dir / "stations_5min.csv"),
        "stations_daily": write_csv(
            result.stations_daily, out_dir / "stations_daily.csv", aggregate.STATION_DECIMALS
        ),
        "sites_daily": write_csv(
            result.sites_daily, out_dir / "sites_daily.csv", aggregate.SITE_DECIMALS
        ),
        "metadata": write_csv(result.metadata, out_dir / "metadata.csv"),
        "maintenance_log": write_csv(
            result.maintenance_log, meta_dir / "maintenance_log.csv", {"duration_hours": 3}
        ),
        "hardware_inventory": write_csv(
            result.hardware_inventory, meta_dir / "hardware_inventory.csv"
        ),
        "sites": write_csv(result.sites, meta_dir / "sites.csv"),
    }
    dictionary = meta_dir / "data_dictionary.csv"
    data_dictionary(result.site_ids).to_csv(dictionary, index=False, lineterminator="\n")
    paths["data_dictionary"] = dictionary
    for cadence in cadences:
        paths.update(write_cadence(result.records, out_dir, cadence))
    return paths


def write_cadence(records: pd.DataFrame, out_dir: Path | str, cadence: str) -> dict[str, Path]:
    """Write ``stations_<label>.csv`` and ``sites_<label>.csv`` for one cadence."""
    out_dir = Path(out_dir)
    label = aggregate.cadence_label(cadence)
    stations = aggregate.resample_stations(records, cadence)
    sites = aggregate.site_means(stations)
    return {
        f"stations_{label}": write_csv(
            stations, out_dir / f"stations_{label}.csv", aggregate.STATION_DECIMALS
        ),
        f"sites_{label}": write_csv(sites, out_dir / f"sites_{label}.csv", aggregate.SITE_DECIMALS),
    }


def write_report(result: Processed, path: Path | str, extra: dict | None = None) -> Path:
    """Write the audit of non-numeric entries, duplicates removed and checks."""
    path = Path(path)
    report = {
        "checks": result.checks,
        "audit": result.audit,
        "maintenance_events": int(len(result.maintenance_log)),
        "metadata": json.loads(result.metadata.to_json(orient="records", date_format="iso")),
        **(extra or {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return path
