"""Synthetic network and exports, so the tests need no real data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

LOGGER = "100"
PROBES = {"A": "201", "B": "202", "C": "203"}


def header(variable: str, probe: str) -> str:
    unit, channel = ("m³/m³", 1) if variable == "Water Content" else ("°C", 2)
    return f"{variable} (RXW-T11 {LOGGER}:{probe}-{channel}),{unit},{LOGGER}-TST"


def write_export(path, times, values: dict[str, list], temperature: float = 20.0):
    columns = {"Line#": np.arange(1, len(times) + 1), "Date": times.strftime("%y-%m-%d %H:%M:%S +0000")}
    for station, probe in PROBES.items():
        columns[header("Water Content", probe)] = values[station]
        columns[header("Temperature", probe)] = [temperature] * len(times)
    pd.DataFrame(columns).to_csv(path, index=False)


@pytest.fixture
def network_dir(tmp_path):
    """Config and two overlapping exports for one site, ``tst``, over two UTC days."""
    config = tmp_path / "config"
    raw = tmp_path / "raw"
    config.mkdir()
    raw.mkdir()
    (config / "sites.csv").write_text(
        "site_id,country,site_name,attribute_source\ntst,Testland,Test farm,synthetic\n"
    )
    rows = ["site_id,station_id,probe_serial,logger_serial,latitude,longitude,depth_cm,orientation,mapping_confirmed"]
    for i, (station, probe) in enumerate(PROBES.items()):
        rows.append(f"tst,{station},{probe},{LOGGER},{-6.8 + i * 0.001},{37.6 + i * 0.001},5,horizontal,true")
    (config / "stations.csv").write_text("\n".join(rows) + "\n")
    (config / "loggers.csv").write_text(
        "site_id,logger_serial,model,latitude,longitude\ntst,100,RX3000,-6.8,37.6\n"
    )
    (config / "exports.csv").write_text("site_id,export_file\ntst,first.csv\ntst,second.csv\n")
    (config / "events.csv").write_text("site_id,station_id,event_type,start_utc,end_utc,description,source\n")
    (config / "site_aliases.csv").write_text("alias,site_id\ntst-old,tst\n")

    # First export: day 1 00:00 to 23:55, with a two-hour logger gap from 10:00 to 11:55.
    day1 = pd.date_range("2025-01-01 00:00", "2025-01-01 23:55", freq="5min", tz="UTC")
    day1 = day1[(day1.hour < 10) | (day1.hour >= 12)]
    values = {
        "A": [0.10] * len(day1),
        "B": [0.20] * len(day1),
        "C": [0.30] * len(day1),
    }
    values["B"] = list(values["B"])
    values["B"][5] = "ERROR"  # 00:25, temperature of that record must be blanked
    write_export(raw / "first.csv", day1, values)

    # Second export: day 1 23:00 (overlap, later export wins) to day 2 23:55.
    day2 = pd.date_range("2025-01-01 23:00", "2025-01-02 23:55", freq="5min", tz="UTC")
    write_export(
        raw / "second.csv",
        day2,
        {"A": [0.15] * len(day2), "B": [0.25] * len(day2), "C": [""] * len(day2)},
    )
    return config, raw
