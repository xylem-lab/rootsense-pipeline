"""Wetting events confined to one station, per site (station replication check).

An event is a rise in water content of at least RISE m3 m-3 within one hour
(12 five-minute steps) at one station; flagged steps less than GAP apart belong
to the same event. An event is confined to one station when neither of the
other two stations at the site rises by more than OTHER m3 m-3 (largest rise
above its running minimum) within +/- WIN of the event start. The first 24 h
after each site's continuous record start are skipped (installation).

With a daily rainfall table (columns site, date, rainfall_mm; for example the
IMERG extraction of insitu-smap-sen1), each event is marked as a rain day when
the day or the day before had at least RAIN mm.

    python scripts/single_station_wetting.py stations_5min.csv \
        [--events-out events.csv] [--rainfall imerg_daily_site_rainfall.csv]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ism_pp.io import read_records
from ism_pp.network import load_network

RISE, OTHER, GAP, WIN = 0.02, 0.01, pd.Timedelta("6h"), pd.Timedelta("12h")
RAIN = 1.0  # mm per day


def continuous_starts(records: pd.DataFrame, network) -> dict[str, pd.Timestamp]:
    """First timestamp of each site after any installation-check records."""
    starts = {}
    for site_id, group in records.groupby("site_id"):
        times = group["timestamp_utc"]
        start = times.min()
        checks = network.events[
            (network.events.site_id == site_id) & (network.events.event_type == "installation_check")
        ]
        for end in pd.to_datetime(checks.end_utc, utc=True):
            start = max(start, times[times > end].min())
        starts[site_id] = start
    return starts


def find_events(records: pd.DataFrame, starts: dict[str, pd.Timestamp]) -> pd.DataFrame:
    series = {}
    for (site, station), group in records.groupby(["site_id", "station_id"]):
        t0 = starts[site] + pd.Timedelta("24h")
        x = group[group.timestamp_utc >= t0].set_index("timestamp_utc").vwc.sort_index()
        x = x[~x.index.duplicated()].resample("5min").mean()
        series[(site, station)] = x

    rows = []
    for (site, station), x in series.items():
        flag = ((x - x.shift(12)) >= RISE).fillna(False)
        last = None
        for t in x.index[flag.values]:
            if last is None or t - last > GAP:
                base = x[t - pd.Timedelta("1h") : t].min()
                peak = x[t : t + pd.Timedelta("6h")].max()
                other = []
                for key, y in series.items():
                    if key[0] == site and key[1] != station:
                        w = y[t - WIN : t + WIN]
                        other.append((w - w.cummin()).max() if w.notna().sum() >= 10 else np.nan)
                finite = np.isfinite(other)
                rows.append(
                    {
                        "site": site,
                        "station": station,
                        "start_utc": t,
                        "rise": peak - base,
                        "others_max_rise": np.nanmax(other) if finite.any() else np.nan,
                        "n_others": int(finite.sum()),
                    }
                )
            last = t
    events = pd.DataFrame(rows)
    events["single_station"] = (events.n_others == 2) & (events.others_max_rise < OTHER)
    return events


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("records", type=Path, help="stations_5min.csv")
    parser.add_argument("--events-out", type=Path, help="write every event to this CSV")
    parser.add_argument("--rainfall", type=Path, help="daily rainfall CSV: site, date, rainfall_mm")
    parser.add_argument("--config", type=Path, help="configuration folder (default: config/)")
    args = parser.parse_args(argv)

    network = load_network(args.config)
    records = read_records(args.records)
    events = find_events(records, continuous_starts(records, network))

    print(events.groupby("site").agg(events=("start_utc", "size"), single_station=("single_station", "sum")))
    single = events[events.single_station]
    print(
        single.groupby(["site", "station"])
        .agg(n=("rise", "size"), rise_min=("rise", "min"), rise_max=("rise", "max"), rise_median=("rise", "median"))
        .round(3)
    )
    for site, group in events.groupby("site"):
        months = group.start_utc.dt.strftime("%Y-%m")
        print(f"\n{site}: events by month")
        print(pd.crosstab(months, group.single_station))

    if args.rainfall:
        rain = pd.read_csv(args.rainfall, parse_dates=["date"])
        rain["site"] = rain["site"].astype(str).map(network.canonical_site)
        by_site = {s: g.set_index("date").rainfall_mm for s, g in rain.groupby("site")}
        day = events.start_utc.dt.tz_localize(None).dt.normalize()
        events["rain_mm_day"] = [by_site.get(s, pd.Series(dtype=float)).get(d, np.nan) for s, d in zip(events.site, day)]
        events["rain_mm_day_before"] = [
            by_site.get(s, pd.Series(dtype=float)).get(d - pd.Timedelta("1D"), np.nan)
            for s, d in zip(events.site, day)
        ]
        events["rain_day"] = events[["rain_mm_day", "rain_mm_day_before"]].max(axis=1) >= RAIN
        print(events.groupby(["site", "single_station"]).agg(events=("rise", "size"), rain_days=("rain_day", "sum")))
        dry = events[events.single_station & ~events.rain_day]
        print("single-station events without rain:")
        columns = ["site", "station", "start_utc", "rise", "rain_mm_day_before", "rain_mm_day"]
        print(dry[columns].round(3).to_string(index=False))
    if args.events_out:
        events.to_csv(args.events_out, index=False)
        print(f"Wrote {args.events_out}")


if __name__ == "__main__":
    main()
