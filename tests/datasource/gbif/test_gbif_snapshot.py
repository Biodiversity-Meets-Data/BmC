from unittest.mock import MagicMock, patch
import duckdb
import pandas as pd
import pytest

from bmc.datasource.gbif.snapshot import (
    _parse_resolution_meters,
    build_duckdb_query_from_config,
    fetch_gbif_snapshot,
    generate_duckdb_query,
    resolve_gbif_snapshot_path,
)


# =============================================================================
# 1. UNIT TESTS: Helpers & Path Resolution
# =============================================================================

@pytest.mark.parametrize(
    "raw,expected",
    [
        ("1km", 1000),
        ("2.5km", 2500),
        ("500m", 500),
        (" 250 m ", 250),
        (100, 100),
        (100.9, 100),
        (None, 1000),
        ("invalid", 1000),
    ],
)
def test_parse_resolution_meters(raw, expected):
    assert _parse_resolution_meters(raw, fallback=1000) == expected


def test_resolve_gbif_snapshot_path_explicit():
    path = resolve_gbif_snapshot_path(
        snapshot="/2026-10-01/",
        bucket="my-bucket",
        region="eu-central-1",
    )
    assert path == "s3://my-bucket/occurrence/2026-10-01/occurrence.parquet/*"


def test_resolve_gbif_snapshot_path_latest():
    mock_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
        <CommonPrefixes><Prefix>occurrence/2026-08-01/</Prefix></CommonPrefixes>
        <CommonPrefixes><Prefix>occurrence/2026-10-01/</Prefix></CommonPrefixes>
        <CommonPrefixes><Prefix>occurrence/2026-09-01/</Prefix></CommonPrefixes>
    </ListBucketResult>
    """
    mock_resp = MagicMock()
    mock_resp.read.return_value = mock_xml
    mock_resp.__enter__.return_value = mock_resp

    with patch("urllib.request.urlopen", return_value=mock_resp):
        path = resolve_gbif_snapshot_path(snapshot="latest")

    assert path == "s3://gbif-open-data-eu-central-1/occurrence/2026-10-01/occurrence.parquet/*"


def test_resolve_gbif_snapshot_path_empty_raises():
    mock_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/"></ListBucketResult>
    """
    mock_resp = MagicMock()
    mock_resp.read.return_value = mock_xml
    mock_resp.__enter__.return_value = mock_resp

    with patch("urllib.request.urlopen", return_value=mock_resp):
        with pytest.raises(RuntimeError, match="No snapshots found"):
            resolve_gbif_snapshot_path(snapshot="latest")


# =============================================================================
# 2. UNIT TESTS: SQL Generation & Config Parsing
# =============================================================================

RECT_WKT = "POLYGON((3.0 50.8, 4.0 50.8, 4.0 51.2, 3.0 51.2, 3.0 50.8))"
TRIANGLE_WKT = "POLYGON((3.0 50.8, 4.0 50.8, 3.5 51.2, 3.0 50.8))"


def test_generate_duckdb_query_rectangular_skips_st_within():
    sql = generate_duckdb_query(
        snapshot_path="s3://bucket/occurrence.parquet/*",
        taxonKeys=None,
        columns=["speciesKey", "year"],
        record_type="presence",
        wkt_polygon=RECT_WKT,
        year_range=[2020, 2022],
        month_range=5,
        max_uncertainty=1000,
    )
    assert "decimallatitude BETWEEN 50.8 AND 51.2" in sql
    assert "decimallongitude BETWEEN 3.0 AND 4.0" in sql
    assert "ST_Within(" not in sql
    assert '"year" BETWEEN 2020 AND 2022' in sql
    assert '"month" = 5' in sql
    assert "COALESCE(coordinateuncertaintyinmeters, 1000) <= 1000" in sql
    assert "'PRESENT', 'DETECTED', 'UNKNOWN'" in sql


def test_generate_duckdb_query_non_rectangular_adds_st_within():
    sql = generate_duckdb_query(
        snapshot_path="local.parquet",
        taxonKeys=None,
        columns=["speciesKey"],
        record_type="absence",
        wkt_polygon=TRIANGLE_WKT,
        includeUnknownStatus=False,
        flag_default_uncertainty=True,
    )
    assert "ST_Within(ST_Point(decimallongitude, decimallatitude)" in sql
    assert "is_default_uncertainty" in sql
    assert "occurrencestatus IS NULL" not in sql
    assert "'ABSENT'" in sql


def test_generate_duckdb_query_validation_errors():
    with pytest.raises(ValueError, match="not present in the GBIF schema"):
        generate_duckdb_query(
            snapshot_path="x.parquet",
            taxonKeys=None,
            columns=["not_a_real_gbif_col"],
            record_type="presence",
            wkt_polygon=RECT_WKT,
        )

    with pytest.raises(ValueError, match="record type"):
        generate_duckdb_query(
            snapshot_path="x.parquet",
            taxonKeys=None,
            columns=["speciesKey"],
            record_type="invalid_type",
            wkt_polygon=RECT_WKT,
        )

    with pytest.raises(ValueError, match="Failed to parse wkt_polygon"):
        generate_duckdb_query(
            snapshot_path="x.parquet",
            taxonKeys=None,
            columns=["speciesKey"],
            record_type="presence",
            wkt_polygon="NOT_A_WKT",
        )


def test_build_duckdb_query_from_config_defaults_and_bbox():
    config = {
        "spatial": {
            "target_resolution": "500m",
            "use_bbox": True,
            "bbox": {"long_min": 3.0, "long_max": 4.0, "lat_min": 50.8, "lat_max": 51.2},
        },
        "temporal": {"start_year": 2020, "end_year": 2020, "start_month": 1, "end_month": 6},
        "sources": {
            "gbif": {
                "query_filters": {"fetch_all_taxa": True, "record_type": "presence"},
                "taxonomy": {"lowest_level": None},
                "columns": ["year", "month"],
            }
        },
    }
    sql = build_duckdb_query_from_config(config, snapshot_path="test.parquet")
    assert '"year" = 2020' in sql
    assert '"month" BETWEEN 1 AND 6' in sql
    assert "COALESCE(coordinateuncertaintyinmeters, 500)" in sql


# =============================================================================
# 3. LOCAL DUCKDB EXECUTION TEST (Synthetic Parquet, Offline)
# =============================================================================

def test_generated_sql_executes_against_local_parquet(tmp_path):
    """Verify the generated SQL runs cleanly in DuckDB and applies all filters."""
    parquet_file = tmp_path / "synthetic_gbif.parquet"

    df_in = pd.DataFrame(
        {
            "gbifid": [1, 2, 3, 4, 5],
            "specieskey": [1311477, 1311477, 1311477, 1311477, 1311477],
            "decimallatitude": [51.0, 51.0, 51.0, 48.0, 51.0],   # Row 4 outside bbox
            "decimallongitude": [3.5, 3.5, 3.5, 3.5, 3.5],
            "coordinateuncertaintyinmeters": [500.0, None, 5000.0, 100.0, 100.0],  # Row 3 > max
            "year": [2020, 2020, 2020, 2020, 2020],
            "month": [6, 6, 6, 6, 6],
            "occurrencestatus": ["PRESENT", None, "PRESENT", "PRESENT", "ABSENT"],  # Row 5 absent
            "issue": [[], ["COORDINATE_ROUNDED"], [], [], []],
        }
    )
    df_in.to_parquet(parquet_file)

    sql = generate_duckdb_query(
        snapshot_path=str(parquet_file),
        taxonKeys=None,
        columns=["speciesKey", "year", "month"],
        record_type="presence",
        wkt_polygon=RECT_WKT,
        year_range=2020,
        coordinateUncertainty=1000,
        max_uncertainty=1000,
        includeUnknownStatus=True,
    )

    with duckdb.connect() as con:
        df_out = con.execute(sql).df()

    # Rows 1 (valid) and 2 (NULL uncertainty -> coalesced to 1000, NULL status -> allowed)
    assert set(df_out["gbifid"].tolist()) == {1, 2}


# =============================================================================
# 4. LIVE INTEGRATION TEST: Snapshot vs pygbif.occurrences.search
# =============================================================================

@pytest.mark.integration
def test_snapshot_single_shard_s3_execution(tmp_path):
    """Fast S3 integration test: verifies latest snapshot resolution, httpfs,
    schema compatibility, and DuckDB Parquet export against a single shard (~5-15s)."""
    import urllib.request
    import xml.etree.ElementTree as ET

    bucket = "gbif-open-data-eu-central-1"
    region = "eu-central-1"

    latest_glob = resolve_gbif_snapshot_path(snapshot="latest", bucket=bucket, region=region)
    prefix = latest_glob.removeprefix(f"s3://{bucket}/").removesuffix("*")

    # Fetch the first actual Parquet shard key from S3
    list_url = f"https://{bucket}.s3.{region}.amazonaws.com/?list-type=2&prefix={prefix}&max-keys=5"
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    with urllib.request.urlopen(list_url) as resp:
        root = ET.fromstring(resp.read())

    keys = [
        k.text
        for k in root.findall(".//s3:Contents/s3:Key", ns)
        if k.text and not k.text.endswith(("/", "_SUCCESS"))
    ]
    assert keys, f"No Parquet shard files found under s3://{bucket}/{prefix}"
    single_shard_path = f"s3://{bucket}/{keys[0]}"

    recipe = {
        "spatial": {
            "target_resolution": "1km",
            "use_bbox": True,
            "bbox": {"long_min": -180.0, "long_max": 180.0, "lat_min": -90.0, "lat_max": 90.0},
        },
        "temporal": {"start_year": 2020, "end_year": 2020},
        "sources": {
            "gbif": {
                "snapshot": "latest",
                "query_filters": {
                    "fetch_all_taxa": True,
                    "record_type": "presence",
                    "max_uncertainty": 1000,
                    "exclude_issues": [
                        "ZERO_COORDINATE",
                        "COORDINATE_OUT_OF_RANGE",
                        "COORDINATE_INVALID",
                        "COUNTRY_COORDINATE_MISMATCH",
                    ],
                },
                "taxonomy": {"lowest_level": None},
                "columns": ["year"],
            }
        },
    }

    query = build_duckdb_query_from_config(recipe, snapshot_path=single_shard_path)
    out_parquet = tmp_path / "single_shard_sample.parquet"

    with duckdb.connect() as con:
        con.execute("INSTALL httpfs; LOAD httpfs;")
        con.execute(f"SET s3_region='{region}';")
        con.execute(f"COPY ({query} LIMIT 100) TO '{out_parquet}' (FORMAT PARQUET);")

    df = pd.read_parquet(out_parquet)
    assert not df.empty
    assert {"gbifid", "decimallatitude", "decimallongitude", "coordinateuncertaintyinmeters", "year"}.issubset(df.columns)
    assert (df["year"] == 2020).all()
    assert (df["coordinateuncertaintyinmeters"] <= 1000).all()