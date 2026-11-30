"""Local SparkSession builder with Windows-aware environment preflight.

The helper validates Java and Python worker settings before starting the JVM,
keeps localhost settings configurable, and reports available RAM instead of
blindly allocating executor/driver heap.
"""

from __future__ import annotations

import ctypes
import ipaddress
import logging
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from pyspark.sql import SparkSession

logger = logging.getLogger(__name__)

SUPPORTED_JAVA_MAJORS: frozenset[int] = frozenset({8, 11, 17})
_DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_JAVA_DISCOVERY_ROOTS: tuple[Path, ...] = tuple(
    Path(base) / name
    for base in (
        os.environ.get("ProgramFiles", r"C:\Program Files"),
        os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
    )
    for name in ("Eclipse Adoptium", "Java", "Amazon Corretto", "Microsoft")
)


class EnvironmentPreflightError(RuntimeError):
    """Raised when Java/Python/Spark host prerequisites are invalid."""


def _memory_status_windows() -> dict[str, float] | None:
    class MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        status = MemoryStatusEx()
        status.dwLength = ctypes.sizeof(MemoryStatusEx)
        if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        mb = 1024 * 1024
        return {
            "total_phys_mb": status.ullTotalPhys / mb,
            "available_phys_mb": status.ullAvailPhys / mb,
            "total_pagefile_mb": status.ullTotalPageFile / mb,
            "available_pagefile_mb": status.ullAvailPageFile / mb,
            "memory_load_percent": float(status.dwMemoryLoad),
        }
    except (AttributeError, OSError) as exc:
        logger.warning("Could not read Windows memory status: %s", exc)
        return None


def _memory_status_linux() -> dict[str, float] | None:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    values: dict[str, float] = {}
    with meminfo.open(encoding="utf-8") as handle:
        for line in handle:
            if ":" not in line:
                continue
            key, remainder = line.split(":", 1)
            parts = remainder.strip().split()
            if parts and parts[0].isdigit():
                values[key] = int(parts[0]) / 1024  # kB -> MB
    if "MemTotal" not in values:
        return None
    return {
        "total_phys_mb": values["MemTotal"],
        "available_phys_mb": values.get("MemAvailable", values.get("MemFree", 0.0)),
        "memory_load_percent": 0.0,
    }


def get_memory_stats_mb() -> dict[str, float]:
    """Return best-effort physical/pagefile memory figures in MB."""
    stats = _memory_status_windows() if os.name == "nt" else _memory_status_linux()
    if stats is None:
        return {
            "total_phys_mb": 0.0,
            "available_phys_mb": 0.0,
            "total_pagefile_mb": 0.0,
            "available_pagefile_mb": 0.0,
            "memory_load_percent": 0.0,
        }
    return stats


def recommend_driver_memory_mb(
    stats: dict[str, float],
    *,
    reserve_mb: int = 2048,
    fraction: float = 0.25,
    cap_mb: int = 8192,
) -> int | None:
    """Suggest a conservative driver heap; never applies it automatically."""
    available = float(stats.get("available_phys_mb") or 0.0)
    if available <= 0:
        return None
    usable = max(available - reserve_mb, 512.0)
    return int(min(cap_mb, max(1024.0, usable * fraction)))


def discover_java_home() -> Path | None:
    """Find a locally installed JDK when JAVA_HOME is unset (process-local)."""
    if os.name != "nt":
        return None
    for root in _JAVA_DISCOVERY_ROOTS:
        if not root.is_dir():
            continue
        for candidate in sorted(root.iterdir(), reverse=True):
            java_exe = candidate / "bin" / "java.exe"
            if candidate.is_dir() and java_exe.is_file():
                return candidate
    return None


def _parse_java_major(version_output: str) -> tuple[str, int] | None:
    match = re.search(r'version\s+"([^"]+)"', version_output)
    if not match:
        return None
    version = match.group(1)
    major_token = version.split(".")[0]
    if major_token == "1" and "." in version:
        major_token = version.split(".")[1]
    if not major_token.isdigit():
        return None
    return version, int(major_token)


def validate_java(java_home: str | None = None) -> dict[str, Any]:
    """Validate JAVA_HOME and Java version before the Spark JVM is started."""
    configured = java_home or os.environ.get("JAVA_HOME")
    home = Path(configured) if configured else None
    if home is None or not home.is_dir():
        discovered = discover_java_home()
        if discovered is None:
            raise EnvironmentPreflightError(
                "JAVA_HOME is not set or does not point to an existing directory."
            )
        home = discovered
        os.environ["JAVA_HOME"] = str(home)
        logger.warning(
            "JAVA_HOME was unset; using discovered JDK for this process only: %s",
            home,
        )

    java_exe = home / "bin" / ("java.exe" if os.name == "nt" else "java")
    if not java_exe.is_file():
        raise EnvironmentPreflightError(f"Java executable not found: {java_exe}")

    try:
        completed = subprocess.run(
            [str(java_exe), "-version"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise EnvironmentPreflightError(f"Could not run {java_exe}: {exc}") from exc

    parsed = _parse_java_major(completed.stdout + completed.stderr)
    if parsed is None:
        raise EnvironmentPreflightError(
            f"Could not parse Java version from {java_exe}: "
            f"{(completed.stderr or completed.stdout).strip()[:200]}"
        )

    version, major = parsed
    if major not in SUPPORTED_JAVA_MAJORS:
        raise EnvironmentPreflightError(
            f"Java major version {major} ({version}) is not supported by "
            f"Spark 3.5; use one of {sorted(SUPPORTED_JAVA_MAJORS)}."
        )

    return {
        "java_home": str(home),
        "java_exe": str(java_exe),
        "version": version,
        "major": major,
    }


def ensure_python_environment(project_root: str | Path | None = None) -> Path:
    """Point PySpark workers at the project virtualenv without system changes."""
    root = Path(project_root or _DEFAULT_PROJECT_ROOT).resolve()
    python_exe = (
        root / ".venv" / "Scripts" / "python.exe"
        if os.name == "nt"
        else root / ".venv" / "bin" / "python"
    )
    if not python_exe.is_file():
        raise EnvironmentPreflightError(
            f"Project Python interpreter not found: {python_exe}"
        )

    expected = python_exe.resolve()
    for env_name in ("PYSPARK_PYTHON", "PYSPARK_DRIVER_PYTHON"):
        current = os.environ.get(env_name)
        if not current:
            continue
        current_path = Path(current)
        if not current_path.is_file() or current_path.resolve() != expected:
            raise EnvironmentPreflightError(
                f"{env_name}={current!r} does not point to the project "
                f"interpreter {expected}. Unset it or correct it before running."
            )

    os.environ["PYSPARK_PYTHON"] = str(expected)
    os.environ["PYSPARK_DRIVER_PYTHON"] = str(expected)
    return expected


def _validate_localhost(ip: str, label: str) -> str:
    try:
        parsed = ipaddress.ip_address(ip)
    except ValueError as exc:
        raise EnvironmentPreflightError(
            f"{label} must be a valid IP address; got {ip!r}"
        ) from exc
    if not parsed.is_loopback:
        raise EnvironmentPreflightError(
            f"{label} must be a loopback address for local Spark; got {ip!r}"
        )
    return ip


def create_spark_session(
    app_name: str = "M5_ETL_Phase2",
    master: str = "local[*]",
    shuffle_partitions: int = 64,
    auto_broadcast_mb: int = 10,
    driver_host: str = "127.0.0.1",
    driver_bind_address: str = "127.0.0.1",
    adaptive_enabled: bool = True,
    driver_memory_mb: int | None = None,
    executor_memory_mb: int | None = None,
    project_root: str | Path | None = None,
    extra_conf: dict[str, str] | None = None,
    *,
    validate_environment: bool = True,
) -> SparkSession:
    """Create a local SparkSession from validated configuration values."""
    driver_host = _validate_localhost(driver_host, "driver_host")
    driver_bind_address = _validate_localhost(driver_bind_address, "driver_bind_address")
    os.environ["SPARK_LOCAL_IP"] = driver_bind_address

    if validate_environment:
        java_info = validate_java()
        python_exe = ensure_python_environment(project_root)
        memory_stats = get_memory_stats_mb()
        suggested = recommend_driver_memory_mb(memory_stats)
        logger.info(
            "Preflight OK: Java %s (%s), workers=%s, available RAM=%.0f MB",
            java_info["version"],
            java_info["major"],
            python_exe,
            memory_stats["available_phys_mb"],
        )
        if suggested is not None:
            logger.info(
                "Conservative driver-heap suggestion: %d MB (not applied unless "
                "configured explicitly).",
                suggested,
            )

    builder = (
        SparkSession.builder.master(master)
        .appName(app_name)
        .config("spark.driver.host", driver_host)
        .config("spark.driver.bindAddress", driver_bind_address)
        .config("spark.sql.adaptive.enabled", str(bool(adaptive_enabled)).lower())
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config(
            "spark.sql.autoBroadcastJoinThreshold",
            str(auto_broadcast_mb * 1024 * 1024),
        )
        .config("spark.ui.enabled", "false")
    )

    if driver_memory_mb is not None:
        builder = builder.config("spark.driver.memory", f"{driver_memory_mb}m")
    if executor_memory_mb is not None:
        builder = builder.config("spark.executor.memory", f"{executor_memory_mb}m")
    if extra_conf:
        for key, value in extra_conf.items():
            builder = builder.config(key, value)

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    log_jvm_heap(spark)
    logger.info("Spark %s session created (%s).", spark.version, master)
    return spark


def log_jvm_heap(spark: SparkSession) -> dict[str, Any]:
    """Log JVM Runtime memory stats in MB after the JVM has started."""
    runtime = spark.sparkContext._jvm.java.lang.Runtime.getRuntime()
    stats = {
        "max_mb": round(runtime.maxMemory() / (1024 * 1024), 2),
        "total_mb": round(runtime.totalMemory() / (1024 * 1024), 2),
        "free_mb": round(runtime.freeMemory() / (1024 * 1024), 2),
    }
    logger.info(
        "JVM heap - max: %.0f MB, allocated: %.0f MB, free: %.0f MB",
        stats["max_mb"],
        stats["total_mb"],
        stats["free_mb"],
    )
    return stats
