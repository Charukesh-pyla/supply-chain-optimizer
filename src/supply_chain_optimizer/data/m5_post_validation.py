"""Post-transformation validation for Phase 2 Parquet outputs.

All validations run against the staged Parquet outputs before promotion.
The resulting report is the only input to the promotion decision.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from supply_chain_optimizer.data.m5_transform import (
    assert_no_corrupt_records,
    compute_price_diagnostics,
    read_raw_csv,
)

logger = logging.getLogger(__name__)

RECONCILE_DAYS: tuple[str, ...] = (
    "d_1", "d_2", "d_478", "d_957", "d_1435", "d_1912", "d_1913",
)
OUTPUT_DATASETS: tuple[str, ...] = ("sales_enriched", "calendar", "sell_prices")


def validate_row_counts(
    sales_enriched: DataFrame,
    calendar: DataFrame,
    sell_prices: DataFrame,
    expected_counts: dict[str, int],
) -> dict[str, Any]:
    """Verify row counts against the configuration-provided expectations."""
    t0 = time.perf_counter()
    sales_count = sales_enriched.count()
    cal_count = calendar.count()
    sp_count = sell_prices.count()
    elapsed = time.perf_counter() - t0

    result = {
        "sales_enriched": {
            "actual": sales_count,
            "expected": expected_counts["sales_long_rows"],
            "pass": sales_count == expected_counts["sales_long_rows"],
        },
        "calendar": {
            "actual": cal_count,
            "expected": expected_counts["calendar_rows"],
            "pass": cal_count == expected_counts["calendar_rows"],
        },
        "sell_prices": {
            "actual": sp_count,
            "expected": expected_counts["sell_prices_rows"],
            "pass": sp_count == expected_counts["sell_prices_rows"],
        },
        "elapsed_s": round(elapsed, 2),
    }

    for name, info in result.items():
        if name == "elapsed_s":
            continue
        if info["pass"]:
            logger.info("Row count OK: %s = %d", name, info["actual"])
        else:
            logger.error(
                "Row count MISMATCH: %s actual=%d expected=%d",
                name,
                info["actual"],
                info["expected"],
            )
    return result


def validate_key_uniqueness(
    sales_enriched: DataFrame,
    calendar: DataFrame,
    sell_prices: DataFrame,
) -> dict[str, Any]:
    """Verify uniqueness of the canonical keys in each output."""
    result = {}
    for name, df, keys in (
        (
            "sales_enriched",
            sales_enriched,
            ["store_id", "item_id", "d"],
        ),
        ("calendar", calendar, ["d"]),
        (
            "sell_prices",
            sell_prices,
            ["store_id", "item_id", "wm_yr_wk"],
        ),
    ):
        total = df.count()
        distinct = df.select(*keys).distinct().count()
        duplicates = total - distinct
        result[name] = {
            "key": keys,
            "total_rows": total,
            "distinct_keys": distinct,
            "duplicates": duplicates,
            "pass": duplicates == 0,
        }
        if duplicates:
            logger.error("DUPLICATE keys in %s: %d duplicates", name, duplicates)
        else:
            logger.info("Key uniqueness OK: %s", name)
    return result


def validate_null_checks(sales_enriched: DataFrame) -> dict[str, Any]:
    """Check required enriched-sales columns for nulls."""
    non_nullable = [
        "id", "item_id", "dept_id", "cat_id", "store_id", "state_id",
        "d", "day_index", "sales_qty", "date", "wm_yr_wk", "price_matched",
    ]
    expressions = [
        F.sum(F.when(F.col(column).isNull(), 1).otherwise(0)).alias(column)
        for column in non_nullable
    ]
    row = sales_enriched.select(*expressions).first()

    result: dict[str, Any] = {}
    all_pass = True
    for column in non_nullable:
        null_count = int(row[column] or 0)
        result[column] = {"null_count": null_count, "pass": null_count == 0}
        if null_count:
            all_pass = False
            logger.error("NULL values in required column %s: %d", column, null_count)
    result["overall_pass"] = all_pass
    if all_pass:
        logger.info("Null checks passed for all required columns.")
    return result


def validate_sales_qty(sales_enriched: DataFrame) -> dict[str, Any]:
    """Verify sales quantities are non-null and non-negative."""
    stats = sales_enriched.select(
        F.count("*").alias("total"),
        F.coalesce(
            F.sum(F.when(F.col("sales_qty").isNull(), 1).otherwise(0)), F.lit(0)
        ).alias("null_count"),
        F.coalesce(
            F.sum(F.when(F.col("sales_qty") < 0, 1).otherwise(0)), F.lit(0)
        ).alias("negative_count"),
        F.min("sales_qty").alias("min_qty"),
        F.max("sales_qty").alias("max_qty"),
    ).first()

    null_count = int(stats["null_count"] or 0)
    negative_count = int(stats["negative_count"] or 0)
    result = {
        "total": int(stats["total"] or 0),
        "null_count": null_count,
        "negative_count": negative_count,
        "min_qty": stats["min_qty"],
        "max_qty": stats["max_qty"],
        "pass": null_count == 0 and negative_count == 0,
    }

    if result["pass"]:
        logger.info(
            "Sales qty OK: range [%s, %s].", result["min_qty"], result["max_qty"]
        )
    else:
        logger.error(
            "Sales qty issues: %d null, %d negative.", null_count, negative_count
        )
    return result


def validate_calendar_join_coverage(sales_enriched: DataFrame) -> dict[str, Any]:
    """Ensure every sales row found a calendar record."""
    unmatched = int(
        sales_enriched.filter(F.col("date").isNull()).count()
    )
    result = {"unmatched_count": unmatched, "pass": unmatched == 0}
    if result["pass"]:
        logger.info("Calendar join coverage: 100%%.")
    else:
        logger.error(
            "Calendar join: %d sales rows have no matching calendar.", unmatched
        )
    return result


def reconcile_boundary_days(
    sales_enriched: DataFrame,
    spark: SparkSession,
    raw_sales_path: str | Path,
    *,
    days: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Reconcile boundary-day sums with one raw read and one aggregate each."""
    selected_days = list(days or RECONCILE_DAYS)
    raw_df = read_raw_csv(spark, raw_sales_path)
    corrupt_info = assert_no_corrupt_records(raw_df, str(raw_sales_path))
    raw_df = raw_df.drop("_corrupt_record") if "_corrupt_record" in raw_df.columns else raw_df

    result: dict[str, Any] = {}
    all_pass = corrupt_info["pass"]
    missing_days = [day for day in selected_days if day not in raw_df.columns]
    for day in missing_days:
        result[day] = {
            "status": "fail",
            "reason": "column_missing",
            "pass": False,
        }
        all_pass = False
        logger.error("Reconciliation column missing from raw CSV: %s", day)

    present_days = [day for day in selected_days if day not in missing_days]
    if present_days:
        raw_exprs = [
            F.sum(F.col(day).cast("decimal(38,0)")).alias(f"raw_{day}")
            for day in present_days
        ]
        raw_stats = raw_df.agg(*raw_exprs).first()

        long_exprs = [
            F.sum(
                F.when(
                    F.col("d") == day,
                    F.col("sales_qty").cast("decimal(38,0)"),
                )
            ).alias(f"long_{day}")
            for day in present_days
        ]
        long_stats = sales_enriched.select(*long_exprs).first()

        for day in present_days:
            raw_sum = raw_stats[f"raw_{day}"]
            long_sum = long_stats[f"long_{day}"]
            if raw_sum is None:
                result[day] = {
                    "status": "fail",
                    "reason": "raw_sum_null_or_invalid",
                    "raw_sum": None,
                    "long_sum": str(long_sum) if long_sum is not None else None,
                    "pass": False,
                }
                all_pass = False
                logger.error("Reconciliation raw sum is null for %s", day)
                continue

            long_value = long_sum if long_sum is not None else 0
            passed = raw_sum == long_value
            result[day] = {
                "status": "ok" if passed else "fail",
                "raw_sum": str(raw_sum),
                "long_sum": str(long_value),
                "pass": passed,
            }
            if passed:
                logger.info("Reconciliation OK for %s: sum=%s", day, raw_sum)
            else:
                all_pass = False
                logger.error(
                    "Reconciliation MISMATCH for %s: raw=%s long=%s",
                    day,
                    raw_sum,
                    long_value,
                )

    result["corrupt_records"] = corrupt_info["corrupt_records"]
    result["overall_pass"] = all_pass
    return result


def report_parquet_metrics(output_dir: str | Path) -> dict[str, Any]:
    """Gather file count and size statistics for a staged Parquet output."""
    output_path = Path(output_dir)
    path_exists = output_path.is_dir()
    parquet_files = list(output_path.rglob("*.parquet")) if path_exists else []
    sizes = [file.stat().st_size for file in parquet_files]
    result: dict[str, Any] = {
        "path": str(output_path),
        "path_exists": path_exists,
        "file_count": len(parquet_files),
        "total_size_mb": round(sum(sizes) / (1024 * 1024), 2),
        "pass": path_exists and bool(parquet_files),
    }
    if sizes:
        result["min_file_mb"] = round(min(sizes) / (1024 * 1024), 2)
        result["max_file_mb"] = round(max(sizes) / (1024 * 1024), 2)
        result["avg_file_mb"] = round(
            sum(sizes) / len(sizes) / (1024 * 1024), 2
        )
    logger.info(
        "Parquet output %s: %d files, %.1f MB total.",
        output_path,
        result["file_count"],
        result["total_size_mb"],
    )
    return result


def save_etl_report(report: dict[str, Any], output_path: str | Path) -> Path:
    """Save the validation report as JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    report["generated_at"] = datetime.now(UTC).isoformat()
    with out.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)
    logger.info("ETL report saved to %s", out)
    return out


def run_post_validation(
    spark: SparkSession,
    sales_enriched: DataFrame,
    calendar: DataFrame,
    sell_prices: DataFrame,
    raw_sales_path: str | Path,
    processed_dir: str | Path,
    report_path: str | Path,
    *,
    expected_counts: dict[str, int],
    validation_policy: dict[str, bool] | None = None,
    price_validation: dict[str, Any] | None = None,
    join_key_validation: dict[str, Any] | None = None,
    corrupt_records: dict[str, Any] | None = None,
    reconcile_days: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Run every required validation and persist the report."""
    policy = validation_policy or {}
    price_validation = price_validation or {"pass": True, "skipped": True}
    join_key_validation = join_key_validation or {"pass": True, "skipped": True}
    corrupt_records = corrupt_records or {"pass": True, "skipped": True}

    report: dict[str, Any] = {
        "expected_counts": expected_counts,
        "validation_policy": policy,
        "price_validation": price_validation,
        "join_key_validation": join_key_validation,
        "corrupt_records": corrupt_records,
        "parquet_metrics": {},
    }
    overall_pass = True
    t_total = time.perf_counter()

    report["row_counts"] = validate_row_counts(
        sales_enriched, calendar, sell_prices, expected_counts
    )
    if not all(
        value["pass"]
        for key, value in report["row_counts"].items()
        if key != "elapsed_s"
    ):
        overall_pass = False

    report["key_uniqueness"] = validate_key_uniqueness(
        sales_enriched, calendar, sell_prices
    )
    if not all(value["pass"] for value in report["key_uniqueness"].values()):
        overall_pass = False

    report["null_checks"] = validate_null_checks(sales_enriched)
    if not report["null_checks"]["overall_pass"]:
        overall_pass = False

    report["sales_qty"] = validate_sales_qty(sales_enriched)
    if not report["sales_qty"]["pass"]:
        overall_pass = False

    report["calendar_join_coverage"] = validate_calendar_join_coverage(
        sales_enriched
    )
    if not report["calendar_join_coverage"]["pass"]:
        overall_pass = False

    report["price_diagnostics"] = compute_price_diagnostics(sales_enriched)
    q3_failure = bool(
        policy.get("fail_on_missing_price_with_sales", True)
        and report["price_diagnostics"]["q3_no_price_with_sales"] > 0
    )
    invalid_price_failure = bool(
        policy.get("fail_on_invalid_prices", True)
        and not price_validation.get("pass", True)
    )
    report["price_gate"] = {
        "pass": not q3_failure and not invalid_price_failure,
        "missing_price_with_sales_failed": q3_failure,
        "invalid_prices_failed": invalid_price_failure,
    }
    if not report["price_gate"]["pass"]:
        overall_pass = False

    report["boundary_reconciliation"] = reconcile_boundary_days(
        sales_enriched,
        spark,
        raw_sales_path,
        days=reconcile_days,
    )
    if not report["boundary_reconciliation"]["overall_pass"]:
        overall_pass = False

    for dataset in OUTPUT_DATASETS:
        report["parquet_metrics"][dataset] = report_parquet_metrics(
            Path(processed_dir) / dataset
        )
        if not report["parquet_metrics"][dataset]["pass"]:
            overall_pass = False

    for section in ("price_validation", "join_key_validation", "corrupt_records"):
        if not report[section].get("pass", True):
            overall_pass = False

    report["overall_pass"] = overall_pass
    report["total_validation_time_s"] = round(
        time.perf_counter() - t_total, 2
    )
    save_etl_report(report, report_path)
    return report
