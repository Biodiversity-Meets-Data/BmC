import logging
import os
import re
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

import duckdb
import pandas as pd
import shapely.geometry
import shapely.wkt

from bmc.datasource.gbif.sql import (
    GBIF_COLUMNS,
    bbox2polygon_wkt,
    format_column_selects,
    format_taxonomic_filters,
    map_taxonkeys_to_columns,
    resolve_taxonomic_columns,
)


def _parse_resolution_meters(res: str | int | float | None, fallback: int = 1000) -> int:
    """Convert resolution strings like '1km' or '500m' into integer meters."""
    if res is None:
        return fallback
    if isinstance(res, (int, float)):
        return int(res)
    match = re.match(r"^\s*(\d+(?:\.\d+)?)\s*(km|m)?\s*$", str(res).lower())
    if not match:
        return fallback
    val, unit = float(match.group(1)), match.group(2)
    return int(val * 1000) if unit == "km" else int(val)


def resolve_gbif_snapshot_path(
    snapshot: str = "latest",
    bucket: str = "gbif-open-data-eu-central-1",
    region: str = "eu-central-1",
) -> str:
    """Return the S3 glob path for either the 'latest' or a named GBIF Parquet snapshot."""
    if snapshot.lower() != "latest":
        clean_name = snapshot.strip("/")
        return f"s3://{bucket}/occurrence/{clean_name}/occurrence.parquet/*"

    url = f"https://{bucket}.s3.{region}.amazonaws.com/?list-type=2&prefix=occurrence/&delimiter=/"
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

    with urllib.request.urlopen(url) as resp:
        root = ET.fromstring(resp.read())

    snapshots = sorted(
        p.text for p in root.findall(".//s3:CommonPrefixes/s3:Prefix", ns) if p.text
    )
    if not snapshots:
        raise RuntimeError(f"No snapshots found in s3://{bucket}/occurrence/")

    return f"s3://{bucket}/{snapshots[-1]}occurrence.parquet/*"


def generate_duckdb_query(
    snapshot_path: str,
    taxonKeys: list[int | str] | dict[str, list[int | str]] | None,
    columns: list[str],
    record_type: str,
    wkt_polygon: str,
    year_range: int | list[int] | None = None,
    month_range: int | list[int] | None = None,
    coordinateUncertainty: int = 1000,
    max_uncertainty: int | float | None = None,
    includeUnknownStatus: bool = True,
    include_uncertainty: bool = True,
    flag_default_uncertainty: bool = False,
    exclude_issues: list[str] | None = None,
) -> str:
    """Generate a DuckDB SQL query to fetch filtered raw occurrence records."""
    if exclude_issues is None:
        exclude_issues = [
            "ZERO_COORDINATE",
            "COORDINATE_OUT_OF_RANGE",
            "COORDINATE_INVALID",
            "COUNTRY_COORDINATE_MISMATCH",
        ]

    lower_columns = {c.lower() for c in columns}
    lower_gbif_columns = {g.lower() for g in GBIF_COLUMNS}
    if not lower_columns.issubset(lower_gbif_columns):
        invalid_cols = lower_columns - lower_gbif_columns
        raise ValueError(f"Column(s) {invalid_cols} are not present in the GBIF schema.")

    rec_type = record_type.lower()
    if rec_type == "presence":
        rec_type = "occurrence"
    if rec_type not in {"occurrence", "absence", "mixed"}:
        raise ValueError(f"Chosen record type '{record_type}' is invalid.")

    base_cols = list(columns)
    if "gbifid" not in lower_columns:
        base_cols = ["gbifid"] + base_cols

    always_added = {"decimallatitude", "decimallongitude"}
    if include_uncertainty:
        always_added.add("coordinateuncertaintyinmeters")

    filtered_cols = [c for c in base_cols if c.lower() not in always_added]
    select_lines = [f"    {col}" for col in format_column_selects(filtered_cols)]
    select_lines.extend(["    decimallatitude", "    decimallongitude"])

    if include_uncertainty:
        select_lines.append(
            f"    COALESCE(coordinateuncertaintyinmeters, {coordinateUncertainty}) AS coordinateuncertaintyinmeters"
        )
        if flag_default_uncertainty:
            select_lines.append(
                "    (coordinateuncertaintyinmeters IS NULL) AS is_default_uncertainty"
            )

    where_conditions = []

    # 1. Spatial filter: bbox for Parquet row-group pruning + exact WKT if non-rectangular
    try:
        geom = shapely.wkt.loads(wkt_polygon)
        min_lon, min_lat, max_lon, max_lat = geom.bounds
        where_conditions.append(f"decimallatitude BETWEEN {min_lat} AND {max_lat}")
        where_conditions.append(f"decimallongitude BETWEEN {min_lon} AND {max_lon}")
        if not geom.equals(shapely.geometry.box(min_lon, min_lat, max_lon, max_lat)):
            where_conditions.append(
                f"ST_Within(ST_Point(decimallongitude, decimallatitude), ST_GeomFromText('{wkt_polygon}'))"
            )
    except Exception as e:
        raise ValueError(f"Failed to parse wkt_polygon: {e}")

    # 2. Coordinate uncertainty cutoff
    if max_uncertainty is not None:
        where_conditions.append(
            f"COALESCE(coordinateuncertaintyinmeters, {coordinateUncertainty}) <= {max_uncertainty}"
        )

    # 3. Temporal filters
    for col in columns:
        if col.lower() in {"year", "month", "day"}:
            where_conditions.append(f'"{col.lower()}" IS NOT NULL')

    if year_range is not None:
        if isinstance(year_range, (list, tuple)):
            where_conditions.append(f'"year" BETWEEN {year_range[0]} AND {year_range[1]}')
        else:
            where_conditions.append(f'"year" = {year_range}')

    if month_range is not None:
        if isinstance(month_range, (list, tuple)):
            where_conditions.append(f'"month" BETWEEN {month_range[0]} AND {month_range[1]}')
        else:
            where_conditions.append(f'"month" = {month_range}')

    # 4. Issue array exclusion
    if exclude_issues:
        issues_sql = ", ".join(f"'{i}'" for i in exclude_issues)
        where_conditions.append(f"(issue IS NULL OR NOT list_has_any(issue, [{issues_sql}]))")

    # 5. Occurrence status
    status_map = {
        "occurrence": ["'PRESENT'", "'DETECTED'"],
        "absence": ["'ABSENT'", "'NOTDETECTED'", "'NOT_DETECTED'"],
        "mixed": ["'PRESENT'", "'DETECTED'", "'ABSENT'", "'NOTDETECTED'", "'NOT_DETECTED'"],
    }
    status_values = status_map[rec_type].copy()
    if includeUnknownStatus:
        status_values.append("'UNKNOWN'")
        where_conditions.append(
            f"(occurrencestatus IS NULL OR UPPER(occurrencestatus) IN ({', '.join(status_values)}))"
        )
    else:
        where_conditions.append(
            f"UPPER(occurrencestatus) IN ({', '.join(status_values)})"
        )

    # 6. Taxonomic filters
    if taxonKeys:
        taxa_filter = format_taxonomic_filters(taxonKeys)
        if taxa_filter:
            where_conditions.append(taxa_filter)

    select_block = "SELECT\n" + ",\n".join(select_lines)
    from_block = f"FROM read_parquet('{snapshot_path}')"
    where_block = "WHERE\n    " + "\n    AND ".join(where_conditions)

    return f"{select_block}\n{from_block}\n{where_block}"


def build_duckdb_query_from_config(
    config: dict[str, Any],
    snapshot_path: str,
    wkt_polygon: str | None = None,
    map_taxa_via_api: bool = True,
    dataset_uuid: str | None = "7ddf754f-d193-4cc9-b351-99906754a03b",
) -> str:
    """Build a DuckDB query from a project config dict using sql.py helpers."""
    spatial = config.get("spatial", {})
    temporal = config.get("temporal", {})
    gbif_cfg = config.get("sources", {}).get("gbif", {})
    filters = gbif_cfg.get("query_filters", {})
    taxonomy = gbif_cfg.get("taxonomy", {})

    if wkt_polygon is None:
        if spatial.get("use_bbox") and spatial.get("bbox"):
            bbox = spatial["bbox"]
            wkt_polygon = bbox2polygon_wkt(
                (bbox["long_min"], bbox["lat_min"], bbox["long_max"], bbox["lat_max"])
            )
        else:
            raise ValueError("Provide a wkt_polygon or set spatial.use_bbox=true with a valid bbox.")

    tax_cols = resolve_taxonomic_columns(taxonomy.get("lowest_level") or "")
    extra_cols = (gbif_cfg.get("columns") or []) + (gbif_cfg.get("time_cols") or [])

    columns, seen = [], set()
    for col in tax_cols + extra_cols:
        if col and col.lower() not in seen:
            columns.append(col)
            seen.add(col.lower())

    if filters.get("fetch_all_taxa", False):
        taxon_keys = None
    else:
        raw_keys = filters.get("taxon_keys") or []
        if raw_keys and map_taxa_via_api:
            col_uuid = taxonomy.get("dataset_uuid", dataset_uuid)
            taxon_keys = map_taxonkeys_to_columns(raw_keys, dataset_uuid=col_uuid)
        else:
            taxon_keys = raw_keys or None

    start_y, end_y = temporal.get("start_year"), temporal.get("end_year")
    year_range = (
        start_y if start_y == end_y else [int(start_y), int(end_y)]
        if (start_y is not None and end_y is not None)
        else (start_y or end_y)
    )

    start_m, end_m = temporal.get("start_month"), temporal.get("end_month")
    month_range = (
        start_m if start_m == end_m else [int(start_m), int(end_m)]
        if (start_m is not None and end_m is not None)
        else (start_m or end_m)
    )

    default_unc = filters.get("default_Uncertainty")
    if default_unc is None:
        default_unc = _parse_resolution_meters(spatial.get("target_resolution"))

    return generate_duckdb_query(
        snapshot_path=snapshot_path,
        taxonKeys=taxon_keys,
        columns=columns,
        record_type=filters.get("record_type", "presence"),
        wkt_polygon=wkt_polygon,
        year_range=year_range,
        month_range=month_range,
        coordinateUncertainty=int(default_unc),
        max_uncertainty=filters.get("max_uncertainty"),
        exclude_issues=filters.get("exclude_issues"),
    )


def fetch_gbif_snapshot(
    recipe: dict[str, Any],
    wkt_polygon: str | None = None,
    output_parquet_path: str | None = None,
    logger: logging.Logger | None = None,
) -> pd.DataFrame | str:
    """Execute a DuckDB query against a GBIF S3 snapshot.

    If `output_parquet_path` is provided, streams results directly to disk and
    returns the file path. Otherwise returns a Pandas DataFrame.
    """
    gbif_cfg = recipe.get("sources", {}).get("gbif", {})
    snapshot_name = gbif_cfg.get("snapshot", "latest")
    bucket = gbif_cfg.get("snapshot_bucket", "gbif-open-data-eu-central-1")
    region = gbif_cfg.get("snapshot_region", "eu-central-1")

    snapshot_path = resolve_gbif_snapshot_path(
        snapshot=snapshot_name, bucket=bucket, region=region
    )
    if logger:
        logger.info(f"Resolved GBIF snapshot path: {snapshot_path}")

    query = build_duckdb_query_from_config(
        config=recipe,
        snapshot_path=snapshot_path,
        wkt_polygon=wkt_polygon,
    )

    with duckdb.connect() as con:
        con.execute("INSTALL httpfs; LOAD httpfs;")
        con.execute(f"SET s3_region='{region}';")

        if "ST_Within(" in query:
            con.execute("INSTALL spatial; LOAD spatial;")

        if output_parquet_path:
            os.makedirs(os.path.dirname(output_parquet_path), exist_ok=True)
            con.execute(f"COPY ({query}) TO '{output_parquet_path}' (FORMAT PARQUET);")
            return output_parquet_path

        return con.execute(query).df()