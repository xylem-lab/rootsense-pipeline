"""Optional quality flags for the five-minute water content record.

Values are never changed. Each test sets its own bit in ``vwc_qc_flag`` and the
user decides which bits to mask (Dorigo et al., 2013; Caldwell et al., 2019).
The released records carry no flags: range bounds in water content depend on
the calibration in force, and a site-specific calibration is in preparation.

=====  =========  ============================================================
Bit    Name       Meaning
=====  =========  ============================================================
1      missing    no value at a recorded timestamp
2      range      value outside ``[lower, upper]``
4      constant   value unchanged across ``constant_window`` records
8      spike      more than ``spike_k`` robust standard deviations from the
                  centred rolling median (Hampel identifier)
=====  =========  ============================================================

Defaults follow the August 2026 experiment on the June 2026 exports:
0.05 to 0.50 m3 m-3, a 288-record (24 h) constant window and a 577-record
(+/-24 h) Hampel window with k = 3. The Hampel bit flagged 1.9 to 3.8 percent
of each record and marked rainfall-driven wetting fronts as outliers, so it is
a diagnostic only. The suggested mask is ``DEFAULT_MASK`` (bits 1, 2 and 4).

Bit 1 can only mark timestamps the logger recorded. Periods with no record at
all are listed in ``metadata/maintenance_log.csv``.
"""

from __future__ import annotations

import pandas as pd

FLAG_MISSING = 1 << 0
FLAG_RANGE = 1 << 1
FLAG_CONSTANT = 1 << 2
FLAG_SPIKE = 1 << 3
DEFAULT_MASK = FLAG_MISSING | FLAG_RANGE | FLAG_CONSTANT

FLAG_MEANING = {
    FLAG_MISSING: "no value at the recorded timestamp",
    FLAG_RANGE: "value outside physically plausible bounds",
    FLAG_CONSTANT: "value repeated without change across the window",
    FLAG_SPIKE: "value more than k robust standard deviations from the local median",
}

DEFAULTS = {
    "lower": 0.05,
    "upper": 0.50,
    "constant_window": 288,
    "spike_window": 577,
    "spike_k": 3.0,
}


def flag_series(
    values: pd.Series,
    *,
    lower: float = DEFAULTS["lower"],
    upper: float = DEFAULTS["upper"],
    constant_window: int = DEFAULTS["constant_window"],
    spike_window: int = DEFAULTS["spike_window"],
    spike_k: float = DEFAULTS["spike_k"],
) -> pd.Series:
    """Return an integer bitmask per value without modifying ``values``."""
    if lower > upper:
        raise ValueError("lower must be less than or equal to upper")
    if constant_window < 2:
        raise ValueError("constant_window must be at least 2")
    if spike_window < 3:
        raise ValueError("spike_window must be at least 3")
    if spike_k <= 0:
        raise ValueError("spike_k must be positive")

    flags = pd.Series(0, index=values.index, dtype="int16")
    flags |= values.isna().astype("int16") * FLAG_MISSING

    out_of_range = (values < lower) | (values > upper)
    flags |= out_of_range.fillna(False).astype("int16") * FLAG_RANGE

    changed = values.diff().ne(0)
    n_changes = changed.rolling(constant_window, center=True, min_periods=1).sum()
    flags |= n_changes.eq(0).fillna(False).astype("int16") * FLAG_CONSTANT

    median = values.rolling(spike_window, center=True, min_periods=spike_window // 2).median()
    deviation = (values - median).abs()
    mad = deviation.rolling(spike_window, center=True, min_periods=spike_window // 2).median()
    spike = deviation > (spike_k * 1.4826 * mad)
    flags |= spike.fillna(False).astype("int16") * FLAG_SPIKE
    return flags


def flag_records(records: pd.DataFrame, **params) -> pd.DataFrame:
    """Return a copy of a five-minute table with a ``vwc_qc_flag`` column added.

    Each station is flagged on its own series, in time order.
    """
    out = records.copy()
    out["vwc_qc_flag"] = 0
    for _, index in out.groupby(["site_id", "station_id"], sort=False).groups.items():
        station = out.loc[index].sort_values("timestamp_utc")
        out.loc[station.index, "vwc_qc_flag"] = flag_series(station["vwc"], **params)
    out["vwc_qc_flag"] = out["vwc_qc_flag"].astype(int)
    pd.testing.assert_series_equal(out["vwc"], records["vwc"])
    return out


def decode(mask: int) -> list[str]:
    """Return the meanings of the bits set in one flag value."""
    return [meaning for bit, meaning in FLAG_MEANING.items() if mask & bit]
