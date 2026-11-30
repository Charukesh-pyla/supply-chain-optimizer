"""Configuration loading and validation for the Phase 2 M5 ETL pipeline.

The YAML file is the single source of truth for expected row counts and for
Spark runtime settings.  Keeping these values here prevents silent drift
between the executor and the post-validation stage.
"""

from __future__ import annotations

import ipaddress
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when the pipeline configuration is missing or invalid."""


EXPECTED_KEYS: tuple[str, ...] = (
    "raw_data_dir",
    "processed_data_dir",
    "interim_data_dir",
    "report_dir",
    "sales_validation_file",
    "calendar_file",
    "sell_prices_file",
    "spark",
    "unpivot",
    "output",
    "expected",
)

SPARK_KEYS: tuple[str, ...] = (
    "app_name",
    "master",
    "driver_host",
    "driver_bind_address",
    "adaptive_enabled",
    "shuffle_partitions",
    "auto_broadcast_join_threshold_mb",
)

VALIDATION_KEYS: tuple[str, ...] = (
    "fail_on_missing_price_with_sales",
    "fail_on_invalid_prices",
)

EXPECTED_COUNT_KEYS: tuple[str, ...] = (
    "sales_long_rows",
    "calendar_rows",
    "sell_prices_rows",
    "num_series",
    "num_sales_days",
    "num_calendar_days",
)

ALLOWED_COMPRESSION: frozenset[str] = frozenset({"snappy", "gzip", "none"})


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load, parse and validate a YAML pipeline configuration."""
    path = Path(config_path)
    if not path.is_file():
        raise ConfigError(f"Configuration file does not exist: {path}")

    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if not isinstance(raw, dict):
        raise ConfigError("Configuration root must be a YAML mapping.")

    return validate_config(raw)


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate required keys and types, returning the same mapping.

    The function is deliberately strict: an invalid configuration should fail
    before a Spark session is created or any output path is touched.
    """
    _require_keys(config, EXPECTED_KEYS, "root")

    for key in (
        "raw_data_dir",
        "processed_data_dir",
        "interim_data_dir",
        "report_dir",
        "sales_validation_file",
        "calendar_file",
        "sell_prices_file",
    ):
        _require_non_empty_string(config, key, "root")

    spark = _require_mapping(config, "spark", "root")
    _require_keys(spark, SPARK_KEYS, "spark")
    _require_non_empty_string(spark, "app_name", "spark")
    master = _require_non_empty_string(spark, "master", "spark")
    if not master.startswith("local"):
        raise ConfigError(
            "spark.master must be a local[*]-style master for this ETL; "
            f"got {master!r}."
        )
    _validate_loopback_ip(spark["driver_host"], "spark.driver_host")
    _validate_loopback_ip(
        spark["driver_bind_address"], "spark.driver_bind_address"
    )
    _require_bool(spark, "adaptive_enabled", "spark")
    _require_positive_int(spark, "shuffle_partitions", "spark")
    _require_non_negative_int(
        spark, "auto_broadcast_join_threshold_mb", "spark"
    )

    for memory_key in ("driver_memory_mb", "executor_memory_mb"):
        if memory_key in spark and spark[memory_key] is not None:
            _require_positive_int(spark, memory_key, "spark")

    unpivot = _require_mapping(config, "unpivot", "root")
    _require_non_negative_int(unpivot, "chunk_size", "unpivot")

    output = _require_mapping(config, "output", "root")
    compression = _require_non_empty_string(output, "compression", "output").lower()
    if compression not in ALLOWED_COMPRESSION:
        raise ConfigError(
            f"output.compression must be one of {sorted(ALLOWED_COMPRESSION)}; "
            f"got {compression!r}."
        )
    _require_list_of_strings(output, "partition_columns", "output", allow_empty=True)
    _require_list_of_strings(output, "sort_within_columns", "output", allow_empty=True)

    expected = _require_mapping(config, "expected", "root")
    _require_keys(expected, EXPECTED_COUNT_KEYS, "expected")
    counts = {
        key: _require_positive_int(expected, key, "expected")
        for key in EXPECTED_COUNT_KEYS
    }
    if counts["sales_long_rows"] != counts["num_series"] * counts["num_sales_days"]:
        raise ConfigError(
            "expected.sales_long_rows must equal num_series * num_sales_days "
            f"({counts['num_series']} * {counts['num_sales_days']})."
        )
    if counts["calendar_rows"] != counts["num_calendar_days"]:
        raise ConfigError(
            "expected.calendar_rows must equal num_calendar_days "
            f"({counts['num_calendar_days']})."
        )

    if "validation" in config:
        validation = _require_mapping(config, "validation", "root")
        for key in VALIDATION_KEYS:
            if key in validation:
                _require_bool(validation, key, "validation")

    return config


def get_validation_policy(config: dict[str, Any]) -> dict[str, bool]:
    """Return fail-fast policy flags with conservative defaults."""
    validation = config.get("validation", {})
    return {
        "fail_on_missing_price_with_sales": bool(
            validation.get("fail_on_missing_price_with_sales", True)
        ),
        "fail_on_invalid_prices": bool(
            validation.get("fail_on_invalid_prices", True)
        ),
    }


def resolve_project_path(project_root: str | Path, value: str | Path) -> Path:
    """Resolve a configured path and require it to stay inside project root.

    This guard prevents an accidental ``rmtree`` or promotion outside the
    project when a configuration override contains an absolute path.
    """
    root = Path(project_root).resolve()
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ConfigError(
            f"Configured path must be inside {root}: {resolved}"
        ) from exc
    return resolved


def _require_keys(mapping: dict[str, Any], keys: tuple[str, ...], section: str) -> None:
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise ConfigError(f"{section} is missing required keys: {missing}")


def _require_mapping(config: dict[str, Any], key: str, parent: str) -> dict[str, Any]:
    value = config[key]
    if not isinstance(value, dict):
        raise ConfigError(f"{parent}.{key} must be a mapping.")
    return value


def _require_non_empty_string(mapping: dict[str, Any], key: str, parent: str) -> str:
    value = mapping[key]
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{parent}.{key} must be a non-empty string.")
    return value


def _require_bool(mapping: dict[str, Any], key: str, parent: str) -> bool:
    value = mapping[key]
    if not isinstance(value, bool):
        raise ConfigError(f"{parent}.{key} must be a boolean.")
    return value


def _require_positive_int(mapping: dict[str, Any], key: str, parent: str) -> int:
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"{parent}.{key} must be a positive integer.")
    return value


def _require_non_negative_int(mapping: dict[str, Any], key: str, parent: str) -> int:
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"{parent}.{key} must be a non-negative integer.")
    return value


def _require_list_of_strings(
    mapping: dict[str, Any],
    key: str,
    parent: str,
    *,
    allow_empty: bool,
) -> list[str]:
    value = mapping[key]
    if not isinstance(value, list):
        raise ConfigError(f"{parent}.{key} must be a list of strings.")
    if not allow_empty and not value:
        raise ConfigError(f"{parent}.{key} must not be empty.")
    if not all(isinstance(item, str) and item.strip() for item in value):
        raise ConfigError(f"{parent}.{key} must contain only non-empty strings.")
    return value


def _validate_loopback_ip(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{label} must be an IP address string.")
    try:
        parsed = ipaddress.ip_address(value)
    except ValueError as exc:
        raise ConfigError(f"{label} is not a valid IP address: {value!r}") from exc
    if not parsed.is_loopback:
        raise ConfigError(
            f"{label} must be a loopback address for local Spark; got {value!r}."
        )
    return value
