import numpy as np
import pandas as pd
import pytest

from ism_pp.cli import main
from ism_pp.comparison import (
    daily_matchups,
    difference_metrics,
    overpass_matchups,
    read_satellite,
    summarize,
)
from ism_pp.network import load_network
from ism_pp.processing import process_network


@pytest.fixture
def records(network_dir):
    config, raw = network_dir
    return process_network(load_network(config), raw).records


def smap_table(path):
    """A small sensor-cell table in the layout written by smap-sen1 timeseries."""
    rows = []

    def add(site, gid, overpass, when, sm, recommended=True, granule="G1"):
        rows.append(
            {
                "site": site,
                "country": "Testland",
                "gid": gid,
                "resolution": "3km",
                "overpass": overpass,
                "DateTime": when,
                "SoilMoisture_m3m3": sm,
                "recommended": recommended,
                "retrieval_qual_flag": 0 if recommended else 1,
                "surface_flag": 0,
                "date_am": "2025-01-02",
                "date_pm": "2025-01-02",
                "span_hours": 0.0,
                "granule": granule,
            }
        )

    # 06:00: the a.m. and _apm fields hold the same acquisition (counted once).
    add("tst-old", "1", "am", "2025-01-02T06:00:00+00:00", 0.30)
    add("tst-old", "1", "pm", "2025-01-02T06:00:00+00:00", 0.30)
    # 18:00: a second acquisition on the same day, not recommended.
    add("tst-old", "1", "pm", "2025-01-02T18:00:00+00:00", 0.20, recommended=False)
    add("tst-old", "1", "mean", None, 0.25)
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)
    # A repeated header line, as found in one of the earlier outputs.
    with open(path, "a") as fh:
        fh.write(",".join(frame.columns) + "\n")
    return path


def test_difference_metrics():
    satellite = np.array([0.30, 0.35, 0.40, 0.45])
    insitu = np.array([0.20, 0.22, 0.30, 0.31])
    m = difference_metrics(satellite, insitu)
    assert m["n"] == 4
    assert m["bias"] == pytest.approx(np.mean(satellite - insitu))
    assert m["ubrmsd"] ** 2 == pytest.approx(m["rmsd"] ** 2 - m["bias"] ** 2)
    assert m["r"] == pytest.approx(np.corrcoef(satellite, insitu)[0, 1])


def test_smap_reader_counts_each_acquisition_once(tmp_path, network_dir):
    config, _ = network_dir
    path = smap_table(tmp_path / "smap.csv")
    acq = read_satellite(path, "smap-sen1", load_network(config).canonical_site)
    assert list(acq.site_id.unique()) == ["tst"]
    assert len(acq) == 2
    first = acq.iloc[0]
    assert first.n_source_records == 2 and first.fields == "am;apm"
    assert bool(first.recommended) and not bool(acq.iloc[1].recommended)


def test_daily_and_overpass_pairing(tmp_path, network_dir, records):
    config, _ = network_dir
    path = smap_table(tmp_path / "smap.csv")
    acq = read_satellite(path, "smap-sen1", load_network(config).canonical_site)

    daily = daily_matchups(acq, records)
    site = daily[daily.level == "site"].iloc[0]
    assert site.n_acquisitions == 2
    assert site.satellite_sm == pytest.approx(0.25)
    assert site.insitu_sm == pytest.approx(0.20)
    assert not bool(site.recommended)  # one of the two acquisitions is not recommended

    over = overpass_matchups(acq, records, tolerance="15min")
    site = over[over.level == "site"]
    assert len(site) == 2
    assert site.insitu_sm.tolist() == pytest.approx([0.20, 0.20])
    assert site.offset_minutes.tolist() == [0.0, 0.0]

    metrics = summarize(over, bootstrap_samples=0)
    row = metrics[(metrics.quality_scope == "all") & (metrics.level == "site")].iloc[0]
    assert row.n == 2 and row.bias == pytest.approx(0.05)
    assert "recommended" in set(metrics.quality_scope)


def test_nisar_reader(tmp_path):
    path = tmp_path / "nisar.csv"
    pd.DataFrame(
        {
            "site": ["tst", "tst"],
            "DateTime": ["2025-01-02T15:46:25", "2025-01-14T15:46:25"],
            "SoilMoisture_m3m3": [0.07, np.nan],
            "SM_window_mean": [0.06, 0.08],
            "retrievalQualityFlag": [4.0, -9999.0],
            "FileName": ["a.nc", "b.nc"],
        }
    ).to_csv(path, index=False)
    acq = read_satellite(path, "nisar")
    assert len(acq) == 1 and acq.iloc[0].resolution == "200m"
    assert acq.iloc[0].acquisition_utc == pd.Timestamp("2025-01-02 15:46:25", tz="UTC")
    assert pd.isna(acq.iloc[0].recommended)
    window = read_satellite(path, "nisar", sm_column="SM_window_mean")
    assert len(window) == 2


def test_cli_end_to_end(tmp_path, network_dir):
    config, raw = network_dir
    out = tmp_path / "processed"
    assert main(["--config", str(config), "process", "--raw-dir", str(raw), "--out", str(out), "--cadence", "1h"]) == 0
    records = out / "stations_5min.csv"
    assert main(["resample", str(records), "--cadence", "3h", "--out", str(out)]) == 0
    assert (out / "stations_3h.csv").exists() and (out / "sites_3h.csv").exists()

    times = tmp_path / "times.csv"
    pd.DataFrame({"site_id": ["tst-old"], "time_utc": ["2025-01-02 06:00"]}).to_csv(times, index=False)
    at = tmp_path / "at.csv"
    assert main(["--config", str(config), "at-times", str(records), "--times", str(times), "--out", str(at)]) == 0
    assert pd.read_csv(at).query("level == 'site'").vwc.iloc[0] == pytest.approx(0.2)

    qc = tmp_path / "qc.csv"
    assert main(["qc", str(records), "--out", str(qc)]) == 0
    assert "vwc_qc_flag" in pd.read_csv(qc, nrows=2).columns

    smap = smap_table(tmp_path / "smap.csv")
    result = tmp_path / "compare"
    code = main(
        ["--config", str(config), "compare", str(records), "--satellite", str(smap),
         "--product", "smap-sen1", "--bootstrap", "0", "--no-plot", "--out", str(result)]
    )
    assert code == 0
    assert {"matchups.csv", "metrics.csv", "acquisitions.csv"} <= {p.name for p in result.iterdir()}
