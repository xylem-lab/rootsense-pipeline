"""Difference statistics between satellite and in situ soil moisture.

Neither series is a fiducial reference at 1 km, 3 km or 200 m, so the
statistics are differences, not errors (Gruber et al., 2020):

``bias``    mean of satellite minus in situ (positive: satellite wetter)
``rmsd``    root mean square difference
``ubrmsd``  unbiased RMSD, the RMSD after removing each series' mean
``r``       Pearson correlation

Exploratory 95 percent intervals for ubRMSD and R come from a paired
bootstrap. Statistics are computed for all match-ups (``quality_scope="all"``)
and again for those whose retrieval the product recommends
(``quality_scope="recommended"``), when the product has a recommendation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GROUP_KEYS = ["site_id", "product", "resolution", "pairing", "level", "station_id"]


def difference_metrics(satellite, insitu) -> dict[str, float]:
    """Return n, bias, RMSD, ubRMSD and R for paired values."""
    satellite = np.asarray(satellite, dtype=float)
    insitu = np.asarray(insitu, dtype=float)
    difference = satellite - insitu
    bias = float(np.mean(difference))
    rmsd = float(np.sqrt(np.mean(difference**2)))
    ubrmsd = float(
        np.sqrt(np.mean(((satellite - np.mean(satellite)) - (insitu - np.mean(insitu))) ** 2))
    )
    if len(satellite) < 2 or np.std(satellite) == 0 or np.std(insitu) == 0:
        r = np.nan
    else:
        r = float(np.corrcoef(satellite, insitu)[0, 1])
    return {"n": int(len(satellite)), "bias": bias, "rmsd": rmsd, "ubrmsd": ubrmsd, "r": r}


def bootstrap_intervals(satellite, insitu, *, samples: int, seed: int) -> dict[str, float]:
    """Paired-bootstrap 2.5 and 97.5 percentiles of ubRMSD and R."""
    satellite = np.asarray(satellite, dtype=float)
    insitu = np.asarray(insitu, dtype=float)
    empty = {"ubrmsd_ci_low": np.nan, "ubrmsd_ci_high": np.nan, "r_ci_low": np.nan, "r_ci_high": np.nan}
    if samples <= 0 or len(satellite) < 3:
        return empty
    rng = np.random.default_rng(seed)
    n = len(satellite)
    ubrmsd = np.empty(samples)
    r = np.empty(samples)
    for index in range(samples):
        pick = rng.integers(0, n, n)
        metrics = difference_metrics(satellite[pick], insitu[pick])
        ubrmsd[index] = metrics["ubrmsd"]
        r[index] = metrics["r"]
    return {
        "ubrmsd_ci_low": float(np.nanpercentile(ubrmsd, 2.5)),
        "ubrmsd_ci_high": float(np.nanpercentile(ubrmsd, 97.5)),
        "r_ci_low": float(np.nanpercentile(r, 2.5)),
        "r_ci_high": float(np.nanpercentile(r, 97.5)),
    }


def summarize(
    matchups: pd.DataFrame, *, bootstrap_samples: int = 2000, seed: int = 20260724
) -> pd.DataFrame:
    """One row of statistics per site, product, resolution, pairing, level and station."""
    valid = matchups[matchups["satellite_sm"].notna() & matchups["insitu_sm"].notna()].copy()
    valid["station_id"] = valid["station_id"].fillna("")
    scopes = {"all": pd.Series(True, index=valid.index)}
    if valid["recommended"].notna().any():
        scopes["recommended"] = valid["recommended"].fillna(False).astype(bool)

    rows = []
    group_number = 0
    for scope, mask in scopes.items():
        for key, group in valid[mask].groupby(GROUP_KEYS, dropna=False, sort=True):
            satellite = group["satellite_sm"].to_numpy(dtype=float)
            insitu = group["insitu_sm"].to_numpy(dtype=float)
            times = pd.to_datetime(group["date_utc"])
            rows.append(
                {
                    **dict(zip(GROUP_KEYS, key)),
                    "quality_scope": scope,
                    **difference_metrics(satellite, insitu),
                    **bootstrap_intervals(
                        satellite, insitu, samples=bootstrap_samples, seed=seed + group_number
                    ),
                    "start_date": times.min().strftime("%Y-%m-%d"),
                    "end_date": times.max().strftime("%Y-%m-%d"),
                    "satellite_mean": float(np.mean(satellite)),
                    "insitu_mean": float(np.mean(insitu)),
                    "mean_station_spread": (
                        float(group["insitu_std_across_stations"].mean())
                        if key[GROUP_KEYS.index("level")] == "site"
                        else np.nan
                    ),
                }
            )
            group_number += 1
    columns = [
        "quality_scope",
        *GROUP_KEYS,
        "n",
        "bias",
        "rmsd",
        "ubrmsd",
        "r",
        "ubrmsd_ci_low",
        "ubrmsd_ci_high",
        "r_ci_low",
        "r_ci_high",
        "start_date",
        "end_date",
        "satellite_mean",
        "insitu_mean",
        "mean_station_spread",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)
    table = pd.DataFrame(rows)[columns]
    table["level_order"] = table["level"].map({"site": 0, "station": 1})
    table = table.sort_values(
        ["quality_scope", "level_order", "site_id", "resolution", "pairing", "station_id"]
    )
    return table.drop(columns="level_order").reset_index(drop=True)
