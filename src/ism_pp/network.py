"""Network configuration: sites, stations, loggers, exports and field events.

The configuration is a set of plain CSV files, by default ``config/`` at the
repository root, so a new site, station or export needs no code change.

=================  ============================================================
File               Contents
=================  ============================================================
sites.csv          One row per site: identifier, country, name, attributes.
stations.csv       One row per station: probe and logger serials, position,
                   depth. The serials link export columns to stations.
loggers.csv        One row per site logger: serial, model, position.
exports.csv        The raw export file(s) to read for each site, in order.
                   When exports overlap, the later file wins.
events.csv         Field events that cannot be derived from the exports, such
                   as installation checks.
site_aliases.csv   Optional. Older site identifiers mapped to current ones,
                   for reading satellite tables made with the earlier code.
=================  ============================================================
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_ENV = "ISM_PP_CONFIG"

REQUIRED_COLUMNS = {
    "sites.csv": {"site_id", "country", "site_name"},
    "stations.csv": {
        "site_id",
        "station_id",
        "probe_serial",
        "logger_serial",
        "latitude",
        "longitude",
        "depth_cm",
        "orientation",
    },
    "loggers.csv": {"site_id", "logger_serial", "model", "latitude", "longitude"},
    "exports.csv": {"site_id", "export_file"},
    "events.csv": {"site_id", "station_id", "event_type", "start_utc", "end_utc"},
}


def default_config_dir() -> Path:
    """Return ``$ISM_PP_CONFIG`` if set, otherwise ``config/`` in the repository."""
    env = os.environ.get(CONFIG_ENV)
    return Path(env).expanduser() if env else REPO_ROOT / "config"


@dataclass(frozen=True)
class Network:
    """The network configuration, as read from the CSV files."""

    config_dir: Path
    sites: pd.DataFrame
    stations: pd.DataFrame
    loggers: pd.DataFrame
    exports: pd.DataFrame
    events: pd.DataFrame
    aliases: dict[str, str] = field(default_factory=dict)

    @property
    def site_ids(self) -> list[str]:
        return list(self.sites["site_id"])

    def stations_at(self, site_id: str) -> pd.DataFrame:
        return self.stations[self.stations["site_id"] == site_id].reset_index(drop=True)

    def logger_at(self, site_id: str) -> pd.Series:
        return self.loggers[self.loggers["site_id"] == site_id].iloc[0]

    def export_files(self, site_id: str, raw_dir: Path | str) -> list[Path]:
        names = self.exports.loc[self.exports["site_id"] == site_id, "export_file"]
        return [Path(raw_dir) / name for name in names]

    def canonical_site(self, name: str) -> str:
        """Map an older site identifier (for example ``uga-kmj``) to the current one."""
        return self.aliases.get(str(name), str(name))


def _read(config_dir: Path, name: str, **kwargs) -> pd.DataFrame:
    path = config_dir / name
    if not path.exists():
        raise FileNotFoundError(f"Missing configuration file: {path}")
    frame = pd.read_csv(path, dtype=str, **kwargs)
    missing = REQUIRED_COLUMNS.get(name, set()).difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return frame


def load_network(config_dir: Path | str | None = None) -> Network:
    """Read and check the network configuration."""
    config_dir = Path(config_dir) if config_dir else default_config_dir()

    stations = _read(config_dir, "stations.csv")
    loggers = _read(config_dir, "loggers.csv")
    exports = _read(config_dir, "exports.csv")
    sites = _read(config_dir, "sites.csv", keep_default_na=False)
    events = _read(config_dir, "events.csv", keep_default_na=False)
    for frame in (stations, loggers):
        frame["latitude"] = frame["latitude"].astype(float)
        frame["longitude"] = frame["longitude"].astype(float)
    stations["depth_cm"] = stations["depth_cm"].astype(float)

    known = set(sites["site_id"])
    for name, frame in (
        ("stations.csv", stations),
        ("loggers.csv", loggers),
        ("exports.csv", exports),
        ("events.csv", events),
    ):
        unknown = sorted(set(frame["site_id"]) - known)
        if unknown:
            raise ValueError(f"{name} names sites that are not in sites.csv: {unknown}")
    if stations.duplicated(["site_id", "station_id"]).any():
        raise ValueError("stations.csv has a repeated (site_id, station_id) pair")
    if loggers["site_id"].duplicated().any():
        raise ValueError("loggers.csv must have one logger per site")

    aliases: dict[str, str] = {}
    alias_path = config_dir / "site_aliases.csv"
    if alias_path.exists():
        table = pd.read_csv(alias_path, dtype=str)
        for alias, site_id in zip(table["alias"], table["site_id"]):
            if site_id not in known:
                raise ValueError(f"site_aliases.csv maps {alias!r} to unknown site {site_id!r}")
            aliases[alias] = site_id

    return Network(
        config_dir=config_dir,
        sites=sites,
        stations=stations,
        loggers=loggers,
        exports=exports,
        events=events,
        aliases=aliases,
    )
