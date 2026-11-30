"""M5 dataset schema definitions and column-group constants.

Central location for column names, expected counts, metadata column
lists, and PySpark ``StructType`` schemas used throughout Phase 2.
"""

from __future__ import annotations

from pyspark.sql.types import (
    DateType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

# ---------------------------------------------------------------------------
# Column groups
# ---------------------------------------------------------------------------

SALES_METADATA_COLUMNS: tuple[str, ...] = (
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
)

CALENDAR_COLUMNS: tuple[str, ...] = (
    "date",
    "wm_yr_wk",
    "weekday",
    "wday",
    "month",
    "year",
    "d",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "snap_CA",
    "snap_TX",
    "snap_WI",
)

SELL_PRICES_COLUMNS: tuple[str, ...] = (
    "store_id",
    "item_id",
    "wm_yr_wk",
    "sell_price",
)

# ---------------------------------------------------------------------------
# Typed schemas for transformed datasets
#
# Expected row/day counts live only in configs/data_pipeline.yaml and are
# validated by pipeline_config.py; do not duplicate them here.
# ---------------------------------------------------------------------------

CALENDAR_SCHEMA = StructType([
    StructField("date", DateType(), nullable=False),
    StructField("wm_yr_wk", IntegerType(), nullable=False),
    StructField("weekday", StringType(), nullable=False),
    StructField("wday", IntegerType(), nullable=False),
    StructField("month", IntegerType(), nullable=False),
    StructField("year", IntegerType(), nullable=False),
    StructField("d", StringType(), nullable=False),
    StructField("event_name_1", StringType(), nullable=True),
    StructField("event_type_1", StringType(), nullable=True),
    StructField("event_name_2", StringType(), nullable=True),
    StructField("event_type_2", StringType(), nullable=True),
    StructField("snap_CA", IntegerType(), nullable=False),
    StructField("snap_TX", IntegerType(), nullable=False),
    StructField("snap_WI", IntegerType(), nullable=False),
    StructField("day_index", IntegerType(), nullable=False),
])

SELL_PRICES_SCHEMA = StructType([
    StructField("store_id", StringType(), nullable=False),
    StructField("item_id", StringType(), nullable=False),
    StructField("wm_yr_wk", IntegerType(), nullable=False),
    StructField("sell_price", DoubleType(), nullable=False),
])
