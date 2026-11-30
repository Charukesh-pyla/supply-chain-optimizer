"""M5 dataset transformations: read, validate, unpivot, enrich and write.

All functions operate on PySpark DataFrames; raw CSV files are never modified.
Validation helpers are fail-fast and are safe to call from the ETL entry point.
"""

from __future__ import annotations

import csv
import logging
import re
import time
from pathlib import Path
from typing import Any

from pyspark import StorageLevel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DateType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

from supply_chain_optimizer.data.m5_schemas import (
    CALENDAR_COLUMNS,
    SALES_METADATA_COLUMNS,
    SELL_PRICES_COLUMNS,
)

logger = logging.getLogger(__name__)

DAILY_COL_RE = re.compile(r"^d_(\d+)$")
CORRUPT_RECORD_COLUMN = "_corrupt_record"
INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1
INTEGER_RE = r"^[+-]?\d+$"
DOUBLE_RE = r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$"
DATE_RE = r"^\d{4}-\d{2}-\d{2}$"
DAY_RE = r"^d_\d+$"


class DataValidationError(ValueError):
    """Raised when raw or transformed data violates a required invariant."""


# ------------------------------------------------------------------ #
# Reading
# ------------------------------------------------------------------ #


def _header_columns(path: str | Path) -> list[str]:
    """Read only the CSV header to build an explicit all-string schema."""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        first_line = handle.readline()
    if not first_line:
        raise DataValidationError(f"CSV has no header: {path}")
    columns = [column.strip() for column in next(csv.reader([first_line]))]
    if not columns or any(not column for column in columns):
        raise DataValidationError(f"CSV header has empty column names: {path}")
    if len(set(columns)) != len(columns):
        raise DataValidationError(f"CSV header has duplicate column names: {path}")
    if CORRUPT_RECORD_COLUMN in columns:
        raise DataValidationError(
            f"CSV already contains reserved column {CORRUPT_RECORD_COLUMN}: {path}"
        )
    return columns


def read_raw_csv(
    spark: SparkSession,
    path: str | Path,
    *,
    header: bool = True,
    infer_schema: bool = False,
) -> DataFrame:
    """Read a CSV as strings and capture malformed records explicitly.

    An explicit schema is required for Spark's ``columnNameOfCorruptRecord``
    to be populated, so the header is read once in Python and every field is
    declared as a string.
    """
    if not header:
        raise ValueError("read_raw_csv requires header=True for corrupt capture")
    if infer_schema:
        raise ValueError("read_raw_csv requires infer_schema=False for safety")

    schema = StructType(
        [StructField(column, StringType(), True) for column in _header_columns(path)]
        + [StructField(CORRUPT_RECORD_COLUMN, StringType(), True)]
    )
    return (
        spark.read.schema(schema)
        .option("mode", "PERMISSIVE")
        .option("columnNameOfCorruptRecord", CORRUPT_RECORD_COLUMN)
        .csv(str(path), header=True)
    )


def assert_no_corrupt_records(df: DataFrame, source: str) -> dict[str, Any]:
    """Fail if Spark had to quarantine any malformed CSV records."""
    if CORRUPT_RECORD_COLUMN not in df.columns:
        return {"source": source, "corrupt_records": 0, "pass": True}

    corrupt = F.col(CORRUPT_RECORD_COLUMN).isNotNull() & F.coalesce(
        F.trim(F.col(CORRUPT_RECORD_COLUMN).cast("string")) != "", F.lit(False)
    )
    # Spark only fills the corrupt-record field when the full row is
    # materialised; projecting it directly can prune it from the CSV plan.
    materialized = df.select("*").persist(StorageLevel.MEMORY_AND_DISK)
    try:
        count = int(materialized.filter(corrupt).count())
        result = {"source": source, "corrupt_records": count, "pass": count == 0}
        if count:
            samples = [
                row.asDict()
                for row in materialized.filter(corrupt)
                .select(CORRUPT_RECORD_COLUMN)
                .limit(3)
                .collect()
            ]
            result["samples"] = samples
            raise DataValidationError(
                f"{source}: found {count} malformed CSV records; "
                f"first samples={samples}"
            )
    finally:
        materialized.unpersist()
    logger.info("%s: no malformed CSV records found.", source)
    return result


# ------------------------------------------------------------------ #
# Shared validation helpers
# ------------------------------------------------------------------ #


def validate_required_columns(
    df: DataFrame,
    name: str,
    required: tuple[str, ...] | list[str],
) -> None:
    """Raise if any required column is absent from ``df``."""
    actual = set(df.columns)
    missing = [column for column in required if column not in actual]
    if missing:
        raise DataValidationError(f"{name}: missing required columns: {missing}")


_check_required_columns = validate_required_columns


def _without_corrupt_record(df: DataFrame) -> DataFrame:
    if CORRUPT_RECORD_COLUMN in df.columns:
        return df.drop(CORRUPT_RECORD_COLUMN)
    return df


def _validate_nonblank(
    df: DataFrame,
    columns: tuple[str, ...] | list[str],
    name: str,
) -> None:
    validate_required_columns(df, name, columns)
    expressions = []
    for column in columns:
        value = F.trim(F.col(column).cast("string"))
        expressions.append(
            F.sum(F.when(value.isNull() | (value == ""), 1).otherwise(0)).alias(column)
        )
    counts = df.select(*expressions).first()
    blank_counts = {
        column: int(counts[column] or 0) for column in columns if counts[column]
    }
    if blank_counts:
        raise DataValidationError(
            f"{name}: blank/null values in required columns: {blank_counts}"
        )


def _validate_regex_strings(
    df: DataFrame,
    column: str,
    pattern: str,
    name: str,
) -> None:
    validate_required_columns(df, name, [column])
    value = F.trim(F.col(column).cast("string"))
    matches = F.coalesce(value.rlike(pattern), F.lit(False))
    count = int(
        df.select(
            F.sum(F.when(~matches, 1).otherwise(0)).alias("invalid")
        ).first()["invalid"]
        or 0
    )
    if count:
        raise DataValidationError(
            f"{name}: {count} values in '{column}' do not match {pattern!r}"
        )


def _validate_integer_strings(
    df: DataFrame,
    column: str,
    name: str,
    *,
    min_value: int = INT32_MIN,
    max_value: int = INT32_MAX,
) -> None:
    validate_required_columns(df, name, [column])
    value = F.trim(F.col(column).cast("string"))
    numeric = F.coalesce(value.rlike(INTEGER_RE), F.lit(False))
    parsed = value.cast("decimal(20,0)")
    digits = F.regexp_replace(value, r"^[+-]", "")
    out_of_range = numeric & (
        (F.length(digits) > 10)
        | parsed.isNull()
        | (parsed < F.lit(min_value))
        | (parsed > F.lit(max_value))
    )
    invalid = ~numeric | F.coalesce(out_of_range, F.lit(False))
    count = int(
        df.select(F.sum(F.when(invalid, 1).otherwise(0)).alias("invalid"))
        .first()["invalid"]
        or 0
    )
    if count:
        raise DataValidationError(
            f"{name}: {count} invalid '{column}' values; expected integers in "
            f"[{min_value}, {max_value}]"
        )


def _validate_double_strings(
    df: DataFrame,
    column: str,
    name: str,
) -> None:
    validate_required_columns(df, name, [column])
    value = F.trim(F.col(column).cast("string"))
    numeric = F.coalesce(value.rlike(DOUBLE_RE), F.lit(False))
    parsed = value.cast(DoubleType())
    non_finite = F.isnan(parsed) | (parsed == float("inf")) | (
        parsed == float("-inf")
    )
    invalid = ~numeric | parsed.isNull() | F.coalesce(non_finite, F.lit(False))
    count = int(
        df.select(F.sum(F.when(invalid, 1).otherwise(0)).alias("invalid"))
        .first()["invalid"]
        or 0
    )
    if count:
        raise DataValidationError(
            f"{name}: {count} invalid/non-finite '{column}' values"
        )


# ------------------------------------------------------------------ #
# Calendar transformation
# ------------------------------------------------------------------ #


def _validate_calendar_day_range(
    df: DataFrame,
    expected_num_days: int,
) -> None:
    """Require the calendar to cover exactly d_1..d_expected_num_days."""
    validate_required_columns(df, "calendar", ["_day_index_raw"])
    observed = {
        int(row[0])
        for row in df.select("_day_index_raw").distinct().collect()
        if row[0] is not None
    }
    expected = set(range(1, expected_num_days + 1))
    missing = sorted(expected - observed)
    unexpected = sorted(observed - expected)
    if missing or unexpected:
        raise DataValidationError(
            f"calendar: expected exactly d_1..d_{expected_num_days}; "
            f"missing={missing[:10]}, unexpected={unexpected[:10]}"
        )


def transform_calendar(
    df: DataFrame,
    *,
    expected_num_days: int | None = None,
) -> DataFrame:
    """Validate and cast the raw calendar DataFrame.

    ``expected_num_days`` is the calendar range (1969 for M5), not the
    sales-day count (1913).
    """
    validate_required_columns(df, "calendar", CALENDAR_COLUMNS)
    source = _without_corrupt_record(df)

    _validate_nonblank(
        source,
        [
            "date", "wm_yr_wk", "weekday", "wday", "month", "year", "d",
            "snap_CA", "snap_TX", "snap_WI",
        ],
        "calendar",
    )
    _validate_regex_strings(source, "date", DATE_RE, "calendar.date")
    _validate_regex_strings(source, "d", DAY_RE, "calendar.d")
    _validate_integer_strings(source, "wm_yr_wk", "calendar", min_value=1)
    _validate_integer_strings(source, "wday", "calendar", min_value=1, max_value=7)
    _validate_integer_strings(source, "month", "calendar", min_value=1, max_value=12)
    _validate_integer_strings(source, "year", "calendar", min_value=1900, max_value=2100)
    for snap_col in ("snap_CA", "snap_TX", "snap_WI"):
        _validate_integer_strings(
            source, snap_col, "calendar", min_value=0, max_value=1
        )

    event_cols = [
        "event_name_1", "event_type_1", "event_name_2", "event_type_2",
    ]
    result = source
    for column in event_cols:
        result = result.withColumn(
            column,
            F.when(F.trim(F.col(column)) == "", None).otherwise(F.col(column)),
        )

    day_raw = "_day_index_raw"
    result = result.withColumn(
        day_raw,
        F.regexp_extract(F.col("d"), r"^d_(\d+)$", 1),
    )
    _validate_integer_strings(
        result, day_raw, "calendar.day_index", min_value=1, max_value=INT32_MAX
    )
    if expected_num_days is not None:
        # The exact-range helper reports both missing and unexpected days;
        # do not pre-clamp the upper bound here or unexpected days such as
        # d_1970 would be rejected before that diagnostic can be produced.
        _validate_calendar_day_range(result, expected_num_days)

    result = (
        result.withColumn("date", F.col("date").cast(DateType()))
        .withColumn("wm_yr_wk", F.col("wm_yr_wk").cast(IntegerType()))
        .withColumn("wday", F.col("wday").cast(IntegerType()))
        .withColumn("month", F.col("month").cast(IntegerType()))
        .withColumn("year", F.col("year").cast(IntegerType()))
        .withColumn("snap_CA", F.col("snap_CA").cast(IntegerType()))
        .withColumn("snap_TX", F.col("snap_TX").cast(IntegerType()))
        .withColumn("snap_WI", F.col("snap_WI").cast(IntegerType()))
        .withColumn("day_index", F.col(day_raw).cast(IntegerType()))
    )
    return result.select(*CALENDAR_COLUMNS, "day_index")


# ------------------------------------------------------------------ #
# Sell-prices transformation
# ------------------------------------------------------------------ #


def transform_sell_prices(df: DataFrame) -> DataFrame:
    """Validate and cast the raw sell-prices DataFrame."""
    validate_required_columns(df, "sell_prices", SELL_PRICES_COLUMNS)
    source = _without_corrupt_record(df)
    _validate_nonblank(source, ["store_id", "item_id"], "sell_prices")
    _validate_integer_strings(
        source, "wm_yr_wk", "sell_prices", min_value=1
    )
    _validate_double_strings(source, "sell_price", "sell_prices")

    return (
        source.select(*SELL_PRICES_COLUMNS)
        .withColumn("wm_yr_wk", F.col("wm_yr_wk").cast(IntegerType()))
        .withColumn("sell_price", F.col("sell_price").cast(DoubleType()))
    )


def validate_sell_prices(
    df: DataFrame,
    *,
    fail_on_invalid: bool = True,
) -> dict[str, Any]:
    """Count invalid prices and optionally fail on them."""
    stats = df.select(
        F.count("*").alias("total_rows"),
        F.coalesce(
            F.sum(F.when(F.col("sell_price").isNull(), 1).otherwise(0)), F.lit(0)
        ).alias("null_price"),
        F.coalesce(
            F.sum(F.when(F.col("sell_price") <= 0, 1).otherwise(0)), F.lit(0)
        ).alias("non_positive_price"),
        F.coalesce(
            F.sum(
                F.when(
                    F.isnan(F.col("sell_price"))
                    | (F.col("sell_price") == float("inf"))
                    | (F.col("sell_price") == float("-inf")),
                    1,
                ).otherwise(0)
            ),
            F.lit(0),
        ).alias("non_finite_price"),
    ).first()

    result = {
        "total_rows": int(stats["total_rows"] or 0),
        "null_price_count": int(stats["null_price"] or 0),
        "non_positive_price_count": int(stats["non_positive_price"] or 0),
        "non_finite_price_count": int(stats["non_finite_price"] or 0),
    }
    result["invalid_count"] = (
        result["null_price_count"]
        + result["non_positive_price_count"]
        + result["non_finite_price_count"]
    )
    result["pass"] = result["invalid_count"] == 0

    if not result["pass"]:
        logger.error("sell_prices validation failed: %s", result)
        if fail_on_invalid:
            raise DataValidationError(
                "sell_prices validation failed: "
                f"null={result['null_price_count']}, "
                f"non-positive={result['non_positive_price_count']}, "
                f"non-finite={result['non_finite_price_count']}; {result}"
            )
    else:
        logger.info("sell_prices validation passed (%d rows).", result["total_rows"])
    return result


# ------------------------------------------------------------------ #
# Wide-to-long unpivot
# ------------------------------------------------------------------ #


def _daily_columns(df: DataFrame) -> list[str]:
    matches = []
    for column in df.columns:
        match = DAILY_COL_RE.match(column)
        if match:
            matches.append((int(match.group(1)), column))
    return [column for _, column in sorted(matches)]


def _validate_daily_columns(
    df: DataFrame,
    expected_num_days: int | None,
) -> list[str]:
    daily_cols = _daily_columns(df)
    if expected_num_days is None:
        if not daily_cols:
            raise DataValidationError("sales: no d_* daily columns found")
        return daily_cols

    expected = [f"d_{index}" for index in range(1, expected_num_days + 1)]
    if daily_cols != expected:
        missing = [column for column in expected if column not in daily_cols]
        unexpected = [column for column in daily_cols if column not in expected]
        raise DataValidationError(
            f"sales: expected exactly {expected_num_days} contiguous daily "
            f"columns d_1..d_{expected_num_days}; found {len(daily_cols)}. "
            f"missing={missing[:10]}, unexpected={unexpected[:10]}"
        )
    return daily_cols


def unpivot_sales_validation(
    df: DataFrame,
    chunk_size: int = 0,
    *,
    expected_num_days: int | None = None,
) -> DataFrame:
    """Validate and unpivot wide sales into long format."""
    validate_required_columns(df, "sales", SALES_METADATA_COLUMNS)
    source = _without_corrupt_record(df)
    _validate_nonblank(source, SALES_METADATA_COLUMNS, "sales")

    daily_cols = _validate_daily_columns(source, expected_num_days)
    logger.info(
        "Unpivoting %d daily columns with strategy=%s.",
        len(daily_cols),
        f"chunked({chunk_size})" if chunk_size > 0 else "native",
    )

    id_cols = list(SALES_METADATA_COLUMNS)
    t0 = time.perf_counter()

    if chunk_size <= 0:
        long_df = source.unpivot(
            ids=id_cols,
            values=daily_cols,
            variableColumnName="d",
            valueColumnName="sales_raw",
        )
    else:
        chunks = [
            daily_cols[index:index + chunk_size]
            for index in range(0, len(daily_cols), chunk_size)
        ]
        logger.info(
            "Chunked unpivot: %d chunks of size %s.",
            len(chunks),
            [len(chunk) for chunk in chunks],
        )
        parts = [
            source.unpivot(
                ids=id_cols,
                values=chunk,
                variableColumnName="d",
                valueColumnName="sales_raw",
            )
            for chunk in chunks
        ]
        long_df = parts[0]
        for part in parts[1:]:
            long_df = long_df.unionByName(part)

    _validate_integer_strings(
        long_df, "sales_raw", "sales_qty", min_value=0, max_value=INT32_MAX
    )
    long_df = (
        long_df.withColumn("sales_qty", F.col("sales_raw").cast(IntegerType()))
        .drop("sales_raw")
        .withColumn(
            "day_index",
            F.regexp_extract(F.col("d"), r"^d_(\d+)$", 1).cast(IntegerType()),
        )
    )
    logger.info("Unpivot validation and planning took %.2fs.", time.perf_counter() - t0)
    return long_df


# ------------------------------------------------------------------ #
# Enrichment joins
# ------------------------------------------------------------------ #


def validate_join_key_uniqueness(
    calendar: DataFrame,
    sell_prices: DataFrame,
) -> dict[str, Any]:
    """Fail if either right-hand join key contains duplicates."""
    calendar_keys = ["d"]
    price_keys = ["store_id", "item_id", "wm_yr_wk"]
    validate_required_columns(calendar, "calendar", calendar_keys)
    validate_required_columns(sell_prices, "sell_prices", price_keys)

    result = {}
    for name, df, keys in (
        ("calendar", calendar, calendar_keys),
        ("sell_prices", sell_prices, price_keys),
    ):
        duplicate = df.groupBy(*keys).count().filter(F.col("count") > 1).limit(1)
        examples = [row.asDict() for row in duplicate.collect()]
        passed = not examples
        result[name] = {
            "key": keys,
            "duplicates": 0 if passed else len(examples),
            "pass": passed,
            "examples": examples,
        }
        if not passed:
            raise DataValidationError(
                f"{name}: duplicate join keys found for {keys}: {examples}"
            )
    return result


def enrich_sales(
    sales_long: DataFrame,
    calendar: DataFrame,
    sell_prices: DataFrame,
    *,
    validate_keys: bool = True,
) -> DataFrame:
    """Left-join long sales to calendar and prices without dropping sales rows."""
    key_validation = (
        validate_join_key_uniqueness(calendar, sell_prices)
        if validate_keys
        else {}
    )
    logger.info("Pre-join key uniqueness check: %s", key_validation)

    cal_join_cols = [
        "d", "date", "wm_yr_wk", "weekday", "wday", "month", "year",
        "event_name_1", "event_type_1", "event_name_2", "event_type_2",
        "snap_CA", "snap_TX", "snap_WI",
    ]
    validate_required_columns(calendar, "calendar", cal_join_cols)
    cal_subset = calendar.select(*cal_join_cols)

    enriched = sales_long.join(F.broadcast(cal_subset), on="d", how="left")

    price_cols = ["store_id", "item_id", "wm_yr_wk", "sell_price"]
    validate_required_columns(sell_prices, "sell_prices", price_cols)
    sp_subset = sell_prices.select(*price_cols).withColumn(
        "_price_key_present", F.lit(True)
    )
    enriched = enriched.join(
        sp_subset,
        on=["store_id", "item_id", "wm_yr_wk"],
        how="left",
    )

    enriched = (
        enriched
        .withColumn(
            "price_matched",
            F.coalesce(F.col("_price_key_present"), F.lit(False)),
        )
        .drop("_price_key_present")
        .withColumn(
            "has_price",
            F.col("price_matched") & F.col("sell_price").isNotNull(),
        )
    )
    return enriched


# ------------------------------------------------------------------ #
# Writing
# ------------------------------------------------------------------ #


def write_parquet(
    df: DataFrame,
    output_path: str | Path,
    *,
    partition_cols: list[str] | None = None,
    sort_cols: list[str] | None = None,
    mode: str = "overwrite",
    compression: str = "snappy",
) -> None:
    """Write a DataFrame to Parquet with optional partitioning and sorting."""
    writer = df.sortWithinPartitions(*sort_cols) if sort_cols else df
    pq_writer = writer.write.mode(mode).option("compression", compression)
    if partition_cols:
        pq_writer = pq_writer.partitionBy(*partition_cols)
    pq_writer.parquet(str(output_path))


# ------------------------------------------------------------------ #
# Diagnostics
# ------------------------------------------------------------------ #


def get_daily_column_count(df: DataFrame) -> int:
    """Count daily sales columns (d_1, d_2, ...) in a DataFrame."""
    return len(_daily_columns(df))


def compute_price_diagnostics(enriched: DataFrame) -> dict[str, Any]:
    """Compute price/sales quadrants and missing-price diagnostics."""
    has_price = F.coalesce(F.col("has_price"), F.lit(False))
    sales_qty = F.coalesce(F.col("sales_qty"), F.lit(0))
    stats = enriched.select(
        F.count("*").alias("total"),
        F.sum(F.when(has_price & (sales_qty > 0), 1).otherwise(0)).alias("q1"),
        F.sum(F.when(has_price & (sales_qty == 0), 1).otherwise(0)).alias("q2"),
        F.sum(F.when(~has_price & (sales_qty > 0), 1).otherwise(0)).alias("q3"),
        F.sum(F.when(~has_price & (sales_qty == 0), 1).otherwise(0)).alias("q4"),
        F.sum(
            F.when(
                F.coalesce(F.col("price_matched"), F.lit(False))
                & F.col("sell_price").isNull(),
                1,
            ).otherwise(0)
        ).alias("matched_but_null_price"),
    ).first()

    result: dict[str, Any] = {
        "total_rows": int(stats["total"] or 0),
        "q1_price_and_sales": int(stats["q1"] or 0),
        "q2_price_zero_sales": int(stats["q2"] or 0),
        "q3_no_price_with_sales": int(stats["q3"] or 0),
        "q4_no_price_zero_sales": int(stats["q4"] or 0),
        "matched_but_null_price": int(stats["matched_but_null_price"] or 0),
    }

    if result["q3_no_price_with_sales"] > 0:
        q3_rows = (
            enriched.filter(~has_price & (sales_qty > 0))
            .select(
                "store_id", "item_id", "d", "day_index", "sales_qty",
                "wm_yr_wk", "sell_price",
            )
            .limit(10)
            .collect()
        )
        result["q3_sample_rows"] = [row.asDict() for row in q3_rows]
        logger.warning(
            "Found %d rows with sales > 0 but no matching price.",
            result["q3_no_price_with_sales"],
        )
    return result
