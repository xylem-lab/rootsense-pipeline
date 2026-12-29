import numpy as np
import pandas as pd
import pytest

from ism_pp.io import read_records
from ism_pp.network import load_network
from ism_pp.processing import (
    flag_records,
    process_network,
    resample_stations,
    site_means,
    values_at_times,
    write_processed,
)
from ism_pp.processing.aggregate import cadence_label, check_cadence
from ism_pp.processing.qc import FLAG_CONSTANT, FLAG_MISSING, FLAG_RANGE


@pytest.fixture
def processed(network_dir):
    config, raw = network_dir
    return process_network(load_network(config), raw)


def test_standardization(processed):
    records = processed.records
    a = records[records.station_id == "A"].set_index("timestamp_utc")
    b = records[records.station_id == "B"].set_index("timestamp_utc")
    # 264 timestamps on day 1 (two-hour gap) and 288 on day 2, for each of 3 stations.
    assert len(records) == 3 * (264 + 288)
    # The later export wins where exports overlap.
    t = pd.Timestamp("2025-01-01 23:30", tz="UTC")
    assert a.loc[t, "vwc"] == 0.15
    assert a.loc[t, "source_file"] == "second.csv"
    # ERROR becomes missing, and its zero-filled temperature is blanked too.
    t = pd.Timestamp("2025-01-01 00:25", tz="UTC")
    assert np.isnan(b.loc[t, "vwc"]) and np.isnan(b.loc[t, "soil_temperature"])
    assert processed.audit["tst"]["files"]["first.csv"]["B"]["vwc_non_numeric"] == {"ERROR": 1}
    assert processed.audit["tst"]["duplicates_removed"] == 12


def test_daily_tables(processed):
    daily = processed.stations_daily.set_index(["date_utc", "station_id"])
    a1 = daily.loc[("2025-01-01", "A")]
    assert a1.vwc_n_obs == 264
    assert a1.vwc_mean == pytest.approx((252 * 0.10 + 12 * 0.15) / 264)
    assert a1.vwc_completeness == pytest.approx(264 / 288)
    assert daily.loc[("2025-01-01", "B")].vwc_n_obs == 263
    assert daily.loc[("2025-01-02", "C")].vwc_n_obs == 0
    sites = processed.sites_daily.set_index("date_utc")
    # Each station counts equally, whatever its number of observations.
    assert sites.loc["2025-01-02", "vwc_mean"] == pytest.approx(0.20)
    assert sites.loc["2025-01-02", "n_stations"] == 2
    assert processed.checks  # independent check of the site means passed


def test_maintenance_log(processed):
    log = processed.maintenance_log
    gap = log[log.event_type == "logger_gap"].iloc[0]
    assert gap.start_utc == pd.Timestamp("2025-01-01 10:00", tz="UTC")
    assert gap.duration_hours == 2.0 and gap.n_missing_intervals == 24
    no_value = log[log.event_type == "station_no_value"].iloc[0]
    assert no_value.station_id == "C" and no_value.n_missing_intervals == 300


def test_write_and_read_back(processed, tmp_path):
    paths = write_processed(processed, tmp_path / "out", cadences=("1h",))
    assert (tmp_path / "out" / "stations_1h.csv").exists()
    assert (tmp_path / "out" / "metadata" / "data_dictionary.csv").exists()
    records = read_records(paths["stations_5min"])
    pd.testing.assert_series_equal(
        records["vwc"].reset_index(drop=True), processed.records["vwc"].reset_index(drop=True)
    )
    text = paths["stations_5min"].read_text().splitlines()
    assert text[1].startswith("2025-01-01T00:00:00Z,tst,A,0.1,")


def test_hourly_cadence(processed):
    hourly = resample_stations(processed.records, "1h")
    a = hourly[hourly.station_id == "A"].set_index("period_start_utc")
    # 48 hourly bins over two days, including the two empty gap hours.
    assert len(a) == 48
    gap = a.loc[pd.Timestamp("2025-01-01 10:00", tz="UTC")]
    assert gap.vwc_n_obs == 0 and np.isnan(gap.vwc_mean)
    full = a.loc[pd.Timestamp("2025-01-01 03:00", tz="UTC")]
    assert full.vwc_n_obs == 12 and full.vwc_completeness == 1.0
    sites = site_means(hourly)
    assert set(sites.columns) >= {"period_start_utc", "vwc_mean", "n_stations"}


def test_cadence_rules():
    assert cadence_label("1D") == "daily"
    assert cadence_label("60min") == "1h"
    assert cadence_label("30min") == "30min"
    for bad in ("7min", "2D", "1min", "nonsense"):
        with pytest.raises(ValueError):
            check_cadence(bad)


def test_values_at_times_nearest(processed):
    times = pd.DataFrame(
        {
            "site_id": ["tst", "tst"],
            "time_utc": [
                pd.Timestamp("2025-01-02 06:02", tz="UTC"),  # 2 min from 06:00
                pd.Timestamp("2025-01-01 11:00", tz="UTC"),  # inside the logger gap
            ],
        }
    )
    out = values_at_times(processed.records, times, tolerance="15min")
    site = out[out.level == "site"].set_index("time_utc")
    first = site.loc[pd.Timestamp("2025-01-02 06:02", tz="UTC")]
    assert first.vwc == pytest.approx(0.20)
    assert first.offset_minutes == pytest.approx(2.0)
    assert first.n_stations_valid == 2
    assert np.isnan(site.loc[pd.Timestamp("2025-01-01 11:00", tz="UTC")].vwc)
    stations = out[(out.level == "station") & (out.time_utc == pd.Timestamp("2025-01-02 06:02", tz="UTC"))]
    assert list(stations.station_id) == ["A", "B", "C"]
    assert np.isnan(stations.set_index("station_id").loc["C", "vwc"])


def test_values_at_times_window(processed):
    times = pd.DataFrame({"site_id": ["tst"], "time_utc": [pd.Timestamp("2025-01-01 23:00", tz="UTC")]})
    out = values_at_times(processed.records, times, method="window", window="30min")
    a = out[(out.level == "station") & (out.station_id == "A")].iloc[0]
    # 22:45 to 23:15: three values of 0.10 before 23:00 and four of 0.15 from 23:00.
    assert a.n_obs == 7
    assert a.vwc == pytest.approx((3 * 0.10 + 4 * 0.15) / 7)


def test_qc_flags_do_not_change_values(processed):
    records = processed.records.copy()
    records.loc[records.index[0], "vwc"] = 0.9
    flagged = flag_records(records, constant_window=12, spike_window=13)
    pd.testing.assert_series_equal(flagged["vwc"], records["vwc"])
    assert flagged.loc[records.index[0], "vwc_qc_flag"] & FLAG_RANGE
    c = flagged[(flagged.station_id == "C") & flagged.vwc.isna()]
    assert (c.vwc_qc_flag & FLAG_MISSING).all()
    a = flagged[flagged.station_id == "A"]
    assert (a.vwc_qc_flag & FLAG_CONSTANT).any()
