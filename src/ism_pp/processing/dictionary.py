"""Column descriptions for every processed file (written as ``metadata/data_dictionary.csv``)."""

from __future__ import annotations

import pandas as pd


def _join(names: list[str]) -> str:
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " or " + names[-1]


def data_dictionary(site_ids: list[str]) -> pd.DataFrame:
    """Return the data dictionary, naming the given site identifiers."""
    rows = [
        # file, column, type, unit, description
        ("stations_5min.csv", "timestamp_utc", "string", "ISO 8601, UTC", "Observation time."),
        ("stations_5min.csv", "site_id", "string", "", f"Site identifier: {_join(site_ids)}."),
        ("stations_5min.csv", "station_id", "string", "", "Station identifier, unique within a site (A, B or C, matching the node labels in the data descriptor)."),
        ("stations_5min.csv", "vwc", "number", "m3 m-3", "Volumetric water content at 5 cm, manufacturer calibration for mineral soils. Empty when the station returned no valid value at a recorded timestamp."),
        ("stations_5min.csv", "soil_temperature", "number", "degrees C", "Soil temperature at the probe, 5 cm. Empty when missing or when the probe reported an error for that record."),
        ("stations_5min.csv", "source_file", "string", "", "Name of the raw export in raw/ that holds this record."),
        ("stations_5min.csv", "source_line", "integer", "", "Value of the Line# column of that record in the raw export."),
        ("stations_daily.csv", "date_utc", "string", "YYYY-MM-DD, UTC", "UTC calendar day. Every day from the first to the last day of the site record is present, including days with no observations."),
        ("stations_daily.csv", "site_id", "string", "", "Site identifier."),
        ("stations_daily.csv", "station_id", "string", "", "Station identifier."),
        ("stations_daily.csv", "vwc_mean", "number", "m3 m-3", "Arithmetic mean of the valid five-minute water content values in the UTC day. Empty when vwc_n_obs is 0."),
        ("stations_daily.csv", "vwc_n_obs", "integer", "count", "Number of valid five-minute water content values behind vwc_mean."),
        ("stations_daily.csv", "vwc_completeness", "number", "fraction", "vwc_n_obs divided by 288, the number expected in a full day."),
        ("stations_daily.csv", "soil_temperature_mean", "number", "degrees C", "Arithmetic mean of the valid five-minute soil temperature values in the UTC day."),
        ("stations_daily.csv", "soil_temperature_n_obs", "integer", "count", "Number of valid five-minute soil temperature values behind soil_temperature_mean."),
        ("stations_daily.csv", "soil_temperature_completeness", "number", "fraction", "soil_temperature_n_obs divided by 288."),
        ("sites_daily.csv", "date_utc", "string", "YYYY-MM-DD, UTC", "UTC calendar day."),
        ("sites_daily.csv", "site_id", "string", "", "Site identifier."),
        ("sites_daily.csv", "vwc_mean", "number", "m3 m-3", "Site mean: arithmetic mean of the daily means of the stations reporting that day, each station weighted equally."),
        ("sites_daily.csv", "vwc_min", "number", "m3 m-3", "Smallest station daily mean that day."),
        ("sites_daily.csv", "vwc_max", "number", "m3 m-3", "Largest station daily mean that day."),
        ("sites_daily.csv", "vwc_std", "number", "m3 m-3", "Population standard deviation (ddof = 0) of the station daily means. Zero by construction when n_stations is 1."),
        ("sites_daily.csv", "n_stations", "integer", "count", "Number of stations with at least one valid water content value that day."),
        ("sites_daily.csv", "soil_temperature_mean", "number", "degrees C", "Site mean of the station daily soil temperature means."),
        ("sites_daily.csv", "soil_temperature_min", "number", "degrees C", "Smallest station daily soil temperature mean."),
        ("sites_daily.csv", "soil_temperature_max", "number", "degrees C", "Largest station daily soil temperature mean."),
        ("sites_daily.csv", "soil_temperature_std", "number", "degrees C", "Population standard deviation of the station daily soil temperature means."),
        ("sites_daily.csv", "n_stations_temperature", "integer", "count", "Number of stations with at least one valid soil temperature value that day."),
        ("metadata.csv", "site_id", "string", "", "Site identifier used in every other file."),
        ("metadata.csv", "station_id", "string", "", "Station identifier used in every other file."),
        ("metadata.csv", "country", "string", "", "Country of the site."),
        ("metadata.csv", "latitude", "number", "decimal degrees, WGS84", "Station latitude."),
        ("metadata.csv", "longitude", "number", "decimal degrees, WGS84", "Station longitude."),
        ("metadata.csv", "depth_cm", "number", "cm", "Probe installation depth."),
        ("metadata.csv", "orientation", "string", "", "Probe orientation."),
        ("metadata.csv", "sensor_model", "string", "", "Probe model (Onset RXW-T11)."),
        ("metadata.csv", "record_start_utc", "string", "ISO 8601, UTC", "First timestamp with a valid water content value for the station."),
        ("metadata.csv", "record_end_utc", "string", "ISO 8601, UTC", "Last timestamp with a valid water content value for the station."),
        ("metadata.csv", "ease2_200m_row", "integer", "", "Row of the EASE-Grid 2.0 Global (EPSG:6933) 200 m cell containing the station. The 200 m grid is the 5 x 5 subdivision of the 1 km grid and shares its origin."),
        ("metadata.csv", "ease2_200m_col", "integer", "", "Column of the 200 m cell."),
        ("metadata.csv", "ease2_1km_row", "integer", "", "Row of the EASE-Grid 2.0 Global 1 km cell (the SMAP/Sentinel-1 1 km grid)."),
        ("metadata.csv", "ease2_1km_col", "integer", "", "Column of the 1 km cell."),
        ("metadata.csv", "ease2_3km_row", "integer", "", "Row of the EASE-Grid 2.0 Global 3 km cell (the SMAP/Sentinel-1 3 km grid)."),
        ("metadata.csv", "ease2_3km_col", "integer", "", "Column of the 3 km cell."),
        ("metadata/sites.csv", "site_id", "string", "", "Site identifier."),
        ("metadata/sites.csv", "country, site_name", "string", "", "Country and site name."),
        ("metadata/sites.csv", "latitude, longitude", "number", "decimal degrees, WGS84", "Centroid of the three station positions."),
        ("metadata/sites.csv", "logger_latitude, logger_longitude", "number", "decimal degrees, WGS84", "Position of the site data logger."),
        ("metadata/sites.csv", "n_stations", "integer", "count", "Number of stations at the site."),
        ("metadata/sites.csv", "first_record_utc", "string", "ISO 8601, UTC", "First timestamp in the site export."),
        ("metadata/sites.csv", "continuous_record_start_utc", "string", "ISO 8601, UTC", "First timestamp of continuous logging, after any installation check records."),
        ("metadata/sites.csv", "last_record_utc", "string", "ISO 8601, UTC", "Last timestamp in the site export."),
        ("metadata/sites.csv", "koppen_geiger_1991_2020", "string", "", "Koppen-Geiger class at 1 km for 1991 to 2020 (Beck et al., 2023)."),
        ("metadata/sites.csv", "soil_texture_0_5cm, soil_type, irrigation, cropping_pattern, crops, cropping_calendar, terrain", "string", "", "Field descriptions recorded for the site. Soil values are field observations by the RootSense team, not laboratory analyses; bulk density has not been determined."),
        ("metadata/sites.csv", "attribute_source", "string", "", "Origin of the descriptive attributes."),
        ("metadata/hardware_inventory.csv", "site_id, station_id", "string", "", "Logical location of the instrument. station_id is empty for the site logger."),
        ("metadata/hardware_inventory.csv", "component", "string", "", "probe (soil moisture and temperature) or logger (site data logger)."),
        ("metadata/hardware_inventory.csv", "manufacturer, model", "string", "", "Instrument manufacturer and model."),
        ("metadata/hardware_inventory.csv", "serial_number", "string", "", "Instrument serial number as it appears in the raw export headers."),
        ("metadata/hardware_inventory.csv", "first_record_utc, last_record_utc", "string", "ISO 8601, UTC", "First and last export timestamps attributed to this instrument at this location. A replacement adds a new row and leaves station_id unchanged."),
        ("metadata/maintenance_log.csv", "site_id, station_id", "string", "", "Location of the event. station_id is empty for events affecting the whole site."),
        ("metadata/maintenance_log.csv", "event_type", "string", "", "logger_gap: no record for any station. station_no_value: timestamps recorded but the station returned no valid water content. installation_check: records made before continuous logging."),
        ("metadata/maintenance_log.csv", "start_utc, end_utc", "string", "ISO 8601, UTC", "First and last affected five-minute interval."),
        ("metadata/maintenance_log.csv", "duration_hours", "number", "hours", "Duration of the event."),
        ("metadata/maintenance_log.csv", "n_missing_intervals", "integer", "count", "Number of five-minute intervals affected."),
        ("metadata/maintenance_log.csv", "description, cause, source", "string", "", "What the event is, its cause where known, and whether it was derived from the export or reported from the field."),
    ]
    return pd.DataFrame(rows, columns=["file", "column", "type", "unit", "description"])
