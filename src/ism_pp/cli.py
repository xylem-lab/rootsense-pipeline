"""Command line for ism-pp.

Processing (in situ only):
  ism-pp process   --raw-dir DIR --out DIR [--cadence 1h ...]
  ism-pp resample  RECORDS --cadence 1h [--cadence 30min ...] --out DIR
  ism-pp at-times  RECORDS --times CSV --out CSV [--method nearest|window]
  ism-pp qc        RECORDS --out CSV

Comparison (in situ against a satellite product):
  ism-pp compare   RECORDS --satellite CSV --product smap-sen1|nisar|generic --out DIR

RECORDS is a standardized five-minute table (stations_5min.csv).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


def _canonical(config):
    from .network import load_network

    try:
        return load_network(config).canonical_site
    except FileNotFoundError:
        return lambda name: str(name)


def cmd_process(args) -> int:
    from .network import load_network
    from .processing.pipeline import process_network, write_processed, write_report

    network = load_network(args.config)
    result = process_network(network, args.raw_dir)
    paths = write_processed(result, args.out, cadences=tuple(args.cadence))
    paths["report"] = write_report(result, Path(args.out) / "processing_report.json")
    for check in result.checks:
        print(f"  ok  {check}")
    print(f"Wrote {len(paths)} files to {args.out}")
    return 0


def cmd_resample(args) -> int:
    from .io import read_records
    from .processing.pipeline import write_cadence

    records = read_records(args.records, exclude_flags=args.exclude_flags)
    for cadence in args.cadence:
        for path in write_cadence(records, args.out, cadence).values():
            print(f"  wrote {path}")
    return 0


def cmd_at_times(args) -> int:
    from .io import read_records, write_csv
    from .processing.at_times import values_at_times

    records = read_records(args.records, exclude_flags=args.exclude_flags)
    canonical = _canonical(args.config)
    table = pd.read_csv(args.times, low_memory=False)
    for column in (args.site_column, args.time_column):
        if column not in table:
            raise SystemExit(f"{args.times} has no column {column!r}")
    times = pd.DataFrame(
        {
            "site_id": table[args.site_column].astype(str).map(canonical),
            "time_utc": pd.to_datetime(table[args.time_column], utc=True, errors="coerce"),
        }
    ).dropna()
    result = values_at_times(
        records, times, method=args.method, tolerance=args.tolerance, window=args.window
    )
    write_csv(result, args.out, {"vwc": 6, "vwc_std_across_stations": 6, "offset_minutes": 2})
    site = result[result["level"] == "site"]
    print(f"{len(site)} site times, {int(site['vwc'].notna().sum())} with a value. Wrote {args.out}")
    return 0


def cmd_qc(args) -> int:
    from .io import read_records, write_csv
    from .processing.qc import FLAG_MEANING, flag_records

    records = read_records(args.records)
    params = {
        "lower": args.lower,
        "upper": args.upper,
        "constant_window": args.constant_window,
        "spike_window": args.spike_window,
        "spike_k": args.spike_k,
    }
    flagged = flag_records(records, **params)
    write_csv(flagged, args.out)
    summary = {}
    for bit, meaning in FLAG_MEANING.items():
        raised = (flagged["vwc_qc_flag"] & bit) != 0
        summary[f"bit {bit}"] = raised.groupby([flagged.site_id, flagged.station_id]).sum()
    print(pd.DataFrame(summary).to_string())
    print(f"Wrote {args.out}")
    return 0


def cmd_compare(args) -> int:
    from .comparison.collocation import daily_matchups, overpass_matchups
    from .comparison.metrics import summarize
    from .comparison.satellite import read_satellite
    from .io import read_records, write_csv

    records = read_records(args.records, exclude_flags=args.exclude_flags)
    options = {}
    if args.product == "nisar" and args.sm_column:
        options["sm_column"] = args.sm_column
    if args.product == "generic":
        options = {
            "site_column": args.site_column,
            "time_column": args.time_column,
            "sm_column": args.sm_column or "sm",
        }
    acquisitions = read_satellite(args.satellite, args.product, _canonical(args.config), **options)
    if args.site:
        acquisitions = acquisitions[acquisitions["site_id"].isin(args.site)]
        records = records[records["site_id"].isin(args.site)]
    if args.resolution:
        acquisitions = acquisitions[acquisitions["resolution"].isin(args.resolution)]

    if args.pairing == "daily":
        matchups = daily_matchups(acquisitions, records, min_completeness=args.min_completeness)
    else:
        matchups = overpass_matchups(
            acquisitions, records, method=args.method, tolerance=args.tolerance, window=args.window
        )
    if matchups.empty:
        print("No match-ups: check that site identifiers and periods overlap.")
        return 1
    metrics = summarize(matchups, bootstrap_samples=args.bootstrap)

    out = Path(args.out)
    write_csv(acquisitions, out / "acquisitions.csv")
    write_csv(matchups, out / "matchups.csv")
    write_csv(metrics, out / "metrics.csv")
    if not args.no_plot:
        from .comparison.plots import plot_scatter

        plot_scatter(matchups, metrics, out / "scatter.png")
    view = metrics[(metrics["quality_scope"] == "all") & (metrics["level"] == "site")]
    columns = ["site_id", "resolution", "pairing", "n", "bias", "rmsd", "ubrmsd", "r"]
    print(view[columns].round(3).to_string(index=False))
    print(f"Wrote {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ism-pp", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, help="configuration folder (default: config/)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("process", help="standardize raw exports and write daily tables")
    p.add_argument("--raw-dir", type=Path, required=True, help="folder holding the raw exports")
    p.add_argument("--out", type=Path, required=True, help="output folder")
    p.add_argument(
        "--cadence", action="append", default=[], help="extra cadence to write, e.g. 1h (repeatable)"
    )
    p.set_defaults(func=cmd_process)

    def records_args(p, *, flags=True):
        p.add_argument("records", type=Path, help="stations_5min.csv")
        if flags:
            p.add_argument(
                "--exclude-flags",
                type=int,
                default=0,
                help="mask water content where vwc_qc_flag & N is set (e.g. 7); default 0",
            )

    r = sub.add_parser("resample", help="aggregate five-minute records to other cadences")
    records_args(r)
    r.add_argument("--cadence", action="append", required=True, help="e.g. 30min, 1h, 3h, 1D")
    r.add_argument("--out", type=Path, required=True, help="output folder")
    r.set_defaults(func=cmd_resample)

    t = sub.add_parser("at-times", help="in situ values at given times, e.g. overpasses")
    records_args(t)
    t.add_argument("--times", type=Path, required=True, help="CSV with a site and a time column")
    t.add_argument("--site-column", default="site_id")
    t.add_argument("--time-column", default="time_utc", help="times without offset are UTC")
    t.add_argument("--method", choices=["nearest", "window"], default="nearest")
    t.add_argument("--tolerance", default="15min", help="nearest: largest allowed offset")
    t.add_argument("--window", default="30min", help="window: total width centred on the time")
    t.add_argument("--out", type=Path, required=True, help="output CSV")
    t.set_defaults(func=cmd_at_times)

    q = sub.add_parser("qc", help="add optional quality flags (values are not changed)")
    records_args(q, flags=False)
    q.add_argument("--out", type=Path, required=True, help="output CSV")
    q.add_argument("--lower", type=float, default=0.05)
    q.add_argument("--upper", type=float, default=0.50)
    q.add_argument("--constant-window", type=int, default=288)
    q.add_argument("--spike-window", type=int, default=577)
    q.add_argument("--spike-k", type=float, default=3.0)
    q.set_defaults(func=cmd_qc)

    c = sub.add_parser("compare", help="compare in situ records with a satellite product")
    records_args(c)
    c.add_argument("--satellite", type=Path, required=True, help="satellite time-series CSV")
    c.add_argument("--product", choices=["smap-sen1", "nisar", "generic"], required=True)
    c.add_argument("--pairing", choices=["daily", "overpass"], default="daily")
    c.add_argument("--method", choices=["nearest", "window"], default="nearest")
    c.add_argument("--tolerance", default="15min")
    c.add_argument("--window", default="30min")
    c.add_argument("--min-completeness", type=float, default=0.0, help="daily pairing only")
    c.add_argument("--site", nargs="+", help="limit to these site identifiers")
    c.add_argument("--resolution", nargs="+", help="limit to these resolutions, e.g. 3km")
    c.add_argument("--sm-column", help="nisar: e.g. SM_window_mean; generic: default sm")
    c.add_argument("--site-column", default="site_id", help="generic only")
    c.add_argument("--time-column", default="time_utc", help="generic only")
    c.add_argument("--bootstrap", type=int, default=2000, help="bootstrap samples (0 to skip)")
    c.add_argument("--no-plot", action="store_true")
    c.add_argument("--out", type=Path, required=True, help="output folder")
    c.set_defaults(func=cmd_compare)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
