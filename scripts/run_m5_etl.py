"""CLI entry point for the Phase 2 M5 ETL pipeline.

Usage::

    python scripts/run_m5_etl.py [--config CONFIG] [--chunk-size N]

Orchestrates: read → validate → transform → unpivot → enrich → stage Parquet
→ validate staged outputs → promote with backup/rollback → write final report.

Promotion is not globally atomic across the three dataset directories and the
canonical report. Each dataset is moved independently after validation, and a
failed run preserves its staging, backup and quarantine directories. The final
report is serialized to a temporary file, copied into the run directory, and
only then moved over the canonical report with ``os.replace``. Any report-copy
or replacement failure prevents finalization and preserves the run directory.
If the process stops between moves, recovery may need to be performed manually
from the preserved run directory.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Resolve project root (parent of scripts/)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from supply_chain_optimizer.data.m5_post_validation import (  # noqa: E402
    OUTPUT_DATASETS,
    run_post_validation,
    save_etl_report,
)
from supply_chain_optimizer.data.m5_transform import (  # noqa: E402
    assert_no_corrupt_records,
    enrich_sales,
    read_raw_csv,
    transform_calendar,
    transform_sell_prices,
    unpivot_sales_validation,
    validate_join_key_uniqueness,
    validate_sell_prices,
    write_parquet,
)
from supply_chain_optimizer.data.pipeline_config import (  # noqa: E402
    get_validation_policy,
    load_config,
    resolve_project_path,
)
from supply_chain_optimizer.data.safe_output import (  # noqa: E402
    make_run_directory,
    promote_outputs,
    promotion_allowed,
    remove_run_directory,
)
from supply_chain_optimizer.data.spark_session import (  # noqa: E402
    create_spark_session,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("m5_etl")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Phase 2: M5 Data Ingestion and Transformation",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "data_pipeline.yaml",
        help="Path to pipeline YAML config.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Override unpivot chunk size (0 = native, >0 = chunked).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Override raw data directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override processed output directory.",
    )
    return parser.parse_args()


def _validate_input_files(files: dict[str, Path]) -> None:
    """Require every input to be a non-empty regular file."""
    for name, path in files.items():
        if not path.is_file():
            raise FileNotFoundError(f"{name} is not a regular file: {path}")
        if path.stat().st_size == 0:
            raise ValueError(f"{name} is empty: {path}")
        logger.info("Input %s: %s (%d bytes)", name, path, path.stat().st_size)


def _write_failure_report(
    report: dict[str, Any],
    staging_report: Path,
    failure_report: Path,
    run_dir: Path,
    reason: str,
    state: dict[str, Any],
) -> None:
    """Persist an accurate failure report without touching the canonical report."""
    payload = dict(report)
    payload["run_status"] = "failed"
    payload["validation_pass"] = report.get("overall_pass")
    payload["failure_reason"] = reason
    payload["failed_at"] = datetime.now(UTC).isoformat()
    payload["promotion_completed"] = bool(state["promotion_completed"])
    payload["promotion_performed"] = bool(state["promotion_completed"])
    payload["final_report_persisted"] = bool(state["final_report_persisted"])
    payload["report_persistence"] = {
        "stage": state.get("report_persistence_stage"),
        "error": state.get("report_persistence_error"),
        "canonical_report_temp_written": bool(
            state.get("canonical_report_temp_written", False)
        ),
        "run_report_copy_persisted": bool(
            state.get("run_report_copy_persisted", False)
        ),
        "canonical_report_replaced": bool(
            state.get("canonical_report_replaced", False)
        ),
    }
    payload["promotion"] = {
        "completed": bool(state["promotion_completed"]),
        "promoted_datasets": list(state["promoted_datasets"]),
        "details": state.get("promotion_info"),
        "error": state.get("promotion_error"),
        "rollback_report": state.get("rollback_report"),
    }
    payload["recovery"] = {
        "run_dir": str(run_dir),
        "staging_preserved": True,
        "note": (
            "Run directory is preserved with staging, backups and quarantine. "
            "Dataset promotion and report replacement are not globally atomic; "
            "inspect recovery artifacts for manual restoration."
        ),
    }
    try:
        save_etl_report(payload, staging_report)
        save_etl_report(payload, failure_report)
    except OSError:
        logger.exception("Could not write failure report; staging is preserved.")


def _build_final_report(
    report: dict[str, Any],
    processed_dir: Path,
    run_dir: Path,
    promotion_info: dict[str, Any],
) -> dict[str, Any]:
    """Describe the promoted outputs rather than the staged paths."""
    final = dict(report)
    metrics: dict[str, Any] = {}
    for name, info in report.get("parquet_metrics", {}).items():
        item = dict(info)
        item["validated_staging_path"] = item.pop("path", None)
        item["path"] = str(processed_dir / name)
        item["promoted"] = True
        metrics[name] = item

    final["parquet_metrics"] = metrics
    final["processed_dir"] = str(processed_dir)
    final["staging_dir"] = str(run_dir)
    final["promotion"] = {
        "completed": True,
        "promoted_datasets": list(promotion_info.get("promoted", OUTPUT_DATASETS)),
        "details": promotion_info,
    }
    final["promotion_completed"] = True
    final["promotion_performed"] = True
    # Written optimistically: if persistence fails, the previous report stays
    # in place and the failure report records final_report_persisted=False.
    final["final_report_persisted"] = True
    final["run_status"] = "succeeded"
    final["atomicity_note"] = (
        "Datasets were promoted independently with backup/rollback. The report "
        "was replaced atomically per file; this is not a global transaction."
    )
    return final


def _persist_final_report(
    final_report: dict[str, Any],
    canonical_report: Path,
    run_dir: Path,
    state: dict[str, Any],
) -> None:
    """Persist final report artifacts; replace the canonical report last."""
    temp_report = canonical_report.with_name(
        f".{canonical_report.name}.{run_dir.name}.tmp"
    )
    state["report_persistence_stage"] = "canonical_report_temp_write"
    save_etl_report(final_report, temp_report)
    state["canonical_report_temp_written"] = True

    run_copy = run_dir / "reports" / "m5_etl_final_report.json"
    state["report_persistence_stage"] = "run_report_copy"
    run_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(temp_report, run_copy)
    state["run_report_copy_persisted"] = True

    state["report_persistence_stage"] = "canonical_report_replace"
    os.replace(temp_report, canonical_report)
    state["canonical_report_replaced"] = True


def main() -> None:
    """Run the Phase 2 ETL pipeline with staged, gated output promotion."""
    args = parse_args()
    cfg = load_config(args.config)

    raw_dir = resolve_project_path(
        PROJECT_ROOT, args.raw_dir or cfg["raw_data_dir"]
    )
    processed_dir = resolve_project_path(
        PROJECT_ROOT, args.output_dir or cfg["processed_data_dir"]
    )
    interim_root = resolve_project_path(PROJECT_ROOT, cfg["interim_data_dir"])
    report_dir = resolve_project_path(PROJECT_ROOT, cfg["report_dir"])

    chunk_size = (
        args.chunk_size
        if args.chunk_size is not None
        else cfg["unpivot"]["chunk_size"]
    )
    if chunk_size < 0:
        raise ValueError("unpivot.chunk_size must be non-negative")

    output_cfg = cfg["output"]
    partition_cols = output_cfg["partition_columns"]
    sort_cols = output_cfg["sort_within_columns"]
    compression = output_cfg["compression"]
    spark_cfg = cfg["spark"]
    policy = get_validation_policy(cfg)

    input_files = {
        "sales_validation": raw_dir / cfg["sales_validation_file"],
        "calendar": raw_dir / cfg["calendar_file"],
        "sell_prices": raw_dir / cfg["sell_prices_file"],
    }
    _validate_input_files(input_files)

    run_dir = make_run_directory(interim_root)
    staging_root = run_dir / "outputs"
    staging_root.mkdir(parents=True, exist_ok=False)
    for dataset in OUTPUT_DATASETS:
        (staging_root / dataset).mkdir(parents=False, exist_ok=False)

    staging_report = run_dir / "reports" / "m5_etl_report.json"
    canonical_report = report_dir / "m5_etl_report.json"
    failure_report = report_dir / f"m5_etl_report_{run_dir.name}_failed.json"
    report_dir.mkdir(parents=True, exist_ok=True)

    with (run_dir / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(cfg, handle, indent=2, default=str)

    logger.info("Run staging directory: %s", run_dir)

    spark = None
    report: dict[str, Any] = {}
    state: dict[str, Any] = {
        "promotion_completed": False,
        "promoted_datasets": [],
        "final_report_persisted": False,
        "promotion_info": None,
        "promotion_error": None,
        "rollback_report": None,
        "report_persistence_stage": None,
        "report_persistence_error": None,
        "canonical_report_temp_written": False,
        "run_report_copy_persisted": False,
        "canonical_report_replaced": False,
    }
    fatal_error: Exception | None = None
    t_pipeline = time.perf_counter()

    try:
        logger.info("Creating Spark session...")
        spark = create_spark_session(
            app_name=spark_cfg["app_name"],
            master=spark_cfg["master"],
            shuffle_partitions=spark_cfg["shuffle_partitions"],
            auto_broadcast_mb=spark_cfg["auto_broadcast_join_threshold_mb"],
            driver_host=spark_cfg["driver_host"],
            driver_bind_address=spark_cfg["driver_bind_address"],
            adaptive_enabled=spark_cfg["adaptive_enabled"],
            driver_memory_mb=spark_cfg.get("driver_memory_mb"),
            executor_memory_mb=spark_cfg.get("executor_memory_mb"),
            project_root=PROJECT_ROOT,
        )

        logger.info("=" * 60)
        logger.info("STAGE 1: Reading and checking raw CSV files")
        logger.info("=" * 60)
        t0 = time.perf_counter()
        raw_sales = read_raw_csv(spark, input_files["sales_validation"])
        raw_calendar = read_raw_csv(spark, input_files["calendar"])
        raw_prices = read_raw_csv(spark, input_files["sell_prices"])
        corrupt_checks = {
            name: assert_no_corrupt_records(df, str(path))
            for name, df, path in (
                ("sales", raw_sales, input_files["sales_validation"]),
                ("calendar", raw_calendar, input_files["calendar"]),
                ("sell_prices", raw_prices, input_files["sell_prices"]),
            )
        }
        corrupt_records = {
            "checks": corrupt_checks,
            "pass": all(check["pass"] for check in corrupt_checks.values()),
        }
        logger.info("Raw CSVs read and checked in %.2fs.", time.perf_counter() - t0)

        logger.info("=" * 60)
        logger.info("STAGE 2: Transforming calendar and sell_prices")
        logger.info("=" * 60)
        t0 = time.perf_counter()
        calendar = transform_calendar(
            raw_calendar,
            expected_num_days=cfg["expected"]["num_calendar_days"],
        )
        sell_prices = transform_sell_prices(raw_prices)
        price_validation = validate_sell_prices(
            sell_prices,
            fail_on_invalid=policy["fail_on_invalid_prices"],
        )
        logger.info("Sell price validation: %s", price_validation)
        logger.info("Transformations completed in %.2fs.", time.perf_counter() - t0)

        logger.info("=" * 60)
        logger.info("STAGE 3: Unpivoting sales (wide → long)")
        logger.info("=" * 60)
        t0 = time.perf_counter()
        sales_long = unpivot_sales_validation(
            raw_sales,
            chunk_size=chunk_size,
            expected_num_days=cfg["expected"]["num_sales_days"],
        )
        logger.info("Unpivot plan built in %.2fs.", time.perf_counter() - t0)

        logger.info("=" * 60)
        logger.info("STAGE 4: Enriching sales with calendar & prices")
        logger.info("=" * 60)
        t0 = time.perf_counter()
        join_key_validation = validate_join_key_uniqueness(calendar, sell_prices)
        sales_enriched = enrich_sales(
            sales_long,
            calendar,
            sell_prices,
            validate_keys=False,
        )
        logger.info(
            "Enrichment plan built in %.2fs; pre-join keys: %s",
            time.perf_counter() - t0,
            join_key_validation,
        )

        logger.info("=" * 60)
        logger.info("STAGE 5: Writing Parquet outputs to staging")
        logger.info("=" * 60)
        t0 = time.perf_counter()
        write_parquet(
            sales_enriched,
            staging_root / "sales_enriched",
            partition_cols=partition_cols,
            sort_cols=sort_cols,
            compression=compression,
        )
        write_parquet(
            calendar,
            staging_root / "calendar",
            compression=compression,
        )
        write_parquet(
            sell_prices,
            staging_root / "sell_prices",
            compression=compression,
        )
        logger.info("Staged Parquet outputs written in %.2fs.", time.perf_counter() - t0)

        logger.info("=" * 60)
        logger.info("STAGE 6: Validating staged outputs")
        logger.info("=" * 60)
        sales_pq = spark.read.parquet(str(staging_root / "sales_enriched"))
        calendar_pq = spark.read.parquet(str(staging_root / "calendar"))
        prices_pq = spark.read.parquet(str(staging_root / "sell_prices"))

        report = run_post_validation(
            spark=spark,
            sales_enriched=sales_pq,
            calendar=calendar_pq,
            sell_prices=prices_pq,
            raw_sales_path=input_files["sales_validation"],
            processed_dir=staging_root,
            report_path=staging_report,
            expected_counts=cfg["expected"],
            validation_policy=policy,
            price_validation=price_validation,
            join_key_validation=join_key_validation,
            corrupt_records=corrupt_records,
        )
        total_time = time.perf_counter() - t_pipeline
        if promotion_allowed(report):
            logger.info("=" * 60)
            logger.info("STAGE 7: Promoting validated outputs")
            logger.info("=" * 60)
            promotion_info = promote_outputs(
                staging_root,
                processed_dir,
                OUTPUT_DATASETS,
                backup_root=run_dir / "backup",
            )
            state["promotion_completed"] = True
            state["promoted_datasets"] = list(
                promotion_info.get("promoted", OUTPUT_DATASETS)
            )
            state["promotion_info"] = promotion_info

            final_report = _build_final_report(
                report, processed_dir, run_dir, promotion_info
            )
            _persist_final_report(final_report, canonical_report, run_dir, state)
            state["final_report_persisted"] = True
            logger.info(
                "ETL PIPELINE COMPLETED SUCCESSFULLY in %.2fs. Report: %s",
                total_time,
                canonical_report,
            )
        else:
            state["promotion_error"] = "validation_failed"
            logger.error(
                "Validation failed after %.2fs; outputs were NOT promoted. "
                "Staging preserved at %s",
                total_time,
                run_dir,
            )

    except Exception as exc:
        fatal_error = exc
        if not state["promotion_completed"]:
            state["promotion_error"] = f"{type(exc).__name__}: {exc}"
            state["rollback_report"] = getattr(exc, "rollback_report", None)
        elif not state["final_report_persisted"]:
            stage = state.get("report_persistence_stage") or "report_persistence"
            detail = f"{type(exc).__name__}: {exc}"
            state["report_persistence_error"] = detail
            state["promotion_error"] = f"report_persistence[{stage}]: {detail}"
        logger.exception("ETL pipeline failed!")
        raise

    finally:
        if state["promotion_completed"] and state["final_report_persisted"]:
            try:
                remove_run_directory(run_dir, interim_root)
            except Exception:
                logger.exception(
                    "Promotion and report succeeded but cleanup failed; "
                    "staging at %s",
                    run_dir,
                )
        else:
            if fatal_error is None:
                reason = (
                    "validation_failed"
                    if not state["promotion_completed"]
                    else "final_report_persistence_failed"
                )
            else:
                reason = f"exception: {type(fatal_error).__name__}: {fatal_error}"
            _write_failure_report(
                report,
                staging_report,
                failure_report,
                run_dir,
                reason,
                state,
            )
            logger.info("Preserving staging data and reports at %s", run_dir)

        if spark is not None:
            try:
                spark.stop()
                logger.info("Spark session stopped.")
            except Exception:
                logger.exception("Spark shutdown failed; original outcome retained.")

    if fatal_error is None and not (
        state["promotion_completed"] and state["final_report_persisted"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
