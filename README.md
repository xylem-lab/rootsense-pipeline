# RootSense In-Situ Soil Moisture Processing Pipeline (ism-pp)

Processing of in situ soil moisture measurements from the RootSense network, and their comparison with satellite soil moisture.

The code has two separate parts.

- `ism_pp.processing` turns the HOBOlink station exports into standardized five-minute records and aggregates them to any cadence (for example 1 h or daily) or to given times, such as satellite overpasses.
- `ism_pp.comparison` pairs the processed records with a satellite time series (SMAP/Sentinel-1, NISAR or any CSV) and reports bias, RMSD, ubRMSD and R.

Processing never depends on comparison, so the in situ records can be prepared once and compared with any product.

## Install

```bash
pip install -e .
```

## Use

```bash
# Standardize the exports listed in config/exports.csv; write five-minute, daily and hourly tables
ism-pp process --raw-dir path/to/exports --out outputs/processed --cadence 1h

# Any other cadence from the five-minute records (15min, 30min, 3h, 1D, ...)
ism-pp resample outputs/processed/stations_5min.csv --cadence 30min --out outputs/processed

# In situ values at overpass times: nearest record within 15 min, or a window mean
ism-pp at-times outputs/processed/stations_5min.csv --times overpasses.csv --out outputs/at_overpass.csv

# Comparison with SMAP/Sentinel-1 (daily pairing, as in the data descriptor)
ism-pp compare outputs/processed/stations_5min.csv --product smap-sen1 \
    --satellite smap_sen1_gid_timeseries.csv --out outputs/compare_smap

# Comparison with NISAR, pairing each acquisition with the in situ value at its own time
ism-pp compare outputs/processed/stations_5min.csv --product nisar --pairing overpass \
    --satellite nisar_sm_timeseries.csv --out outputs/compare_nisar
```

`ism-pp <command> --help` lists every option.
`ism-pp qc` adds optional quality flags without changing any value.

## New data

Add the new export to `config/exports.csv` and run `ism-pp process` again.
Where exports overlap, the later file wins.
A new site needs rows in `config/sites.csv`, `stations.csv`, `loggers.csv` and `exports.csv`, and no code change.

## Data

The repository holds code and configuration only.

- Station exports: `raw.zip` in the RootSense Zenodo record ([10.5281/zenodo.24645520](https://doi.org/10.5281/zenodo.24645520)).
- SMAP/Sentinel-1 SPL2SMAP_S version 3: https://nsidc.org/data/spl2smap_s/versions/3
- NISAR L3 SME2 soil moisture: https://nisar-docs.asf.alaska.edu/sme2/

The comparison reads satellite values already extracted at the stations, for example `smap_sen1_gid_timeseries.csv` from insitu-smap-sen1 or `nisar_sm_timeseries.csv` from nisar_pipeline.

## Layout

```
config/                    sites, stations, loggers, exports, field events
src/ism_pp/processing/     exports to records; cadences; values at given times; QC flags
src/ism_pp/comparison/     satellite readers; daily and overpass pairing; statistics
scripts/                   Station replication check
tests/                     tests on synthetic exports (pytest)
```

## Licence

MIT. Please cite the RootSense data descriptor and dataset when using this code.
