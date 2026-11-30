"""Safe staging, promotion, rollback and cleanup for ETL outputs.

The canonical ``data/processed`` tree is only replaced after validation has
passed. Promotion is implemented with move + backup + rollback because Windows
cannot rename one non-empty directory over another with ``os.replace``.

This is not a cross-directory atomic transaction. Each dataset is backed up
and moved independently; on failure every applicable rollback action is
attempted. Backups, quarantine directories and staging are preserved under the
run directory for manual inspection. If rollback cannot quarantine or restore a
dataset, the rollback report marks the affected ``data/processed/<dataset>``
path as untrusted and lists the backup/quarantine artifacts needed for manual
recovery. If the process is killed between moves, manual recovery from those
artifacts may be required.
"""

from __future__ import annotations

import logging
import os
import shutil
import stat
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

MoveFunc = Callable[[Path, Path], None]


class OutputPromotionError(RuntimeError):
    """Raised when staged outputs cannot be promoted safely."""


class PromotionRollbackError(OutputPromotionError):
    """Promotion failed; carries the original error and full rollback report."""

    def __init__(
        self,
        promotion_error: Exception,
        rollback_report: dict[str, Any],
    ) -> None:
        self.promotion_error = promotion_error
        self.rollback_report = rollback_report
        super().__init__(
            "Output promotion failed; rollback was attempted: "
            f"{type(promotion_error).__name__}: {promotion_error}. "
            f"Rollback report: {rollback_report}"
        )


def make_run_directory(interim_root: str | Path, prefix: str = "m5_etl") -> Path:
    """Create a unique run directory directly under ``interim_root``."""
    root = Path(interim_root)
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = root / f"{prefix}_{stamp}_{os.getpid()}"
    suffix = 1
    while run_dir.exists():
        run_dir = root / f"{prefix}_{stamp}_{os.getpid()}_{suffix}"
        suffix += 1
    run_dir.mkdir(parents=False, exist_ok=False)
    return run_dir


def promotion_allowed(report: dict[str, Any]) -> bool:
    """Return True only when a validated run is eligible for promotion."""
    return bool(report.get("overall_pass", False))


def promote_outputs(
    staging_root: str | Path,
    processed_root: str | Path,
    dataset_names: list[str] | tuple[str, ...],
    *,
    backup_root: str | Path | None = None,
    move_func: MoveFunc | None = None,
) -> dict[str, Any]:
    """Promote staged datasets into ``processed_root`` with best-effort rollback.

    Each target is first moved into a backup directory, then the staged
    directory is moved into its place. If any move fails, every applicable
    rollback action is attempted independently. Backups, quarantine and staging
    are never deleted here; they remain available for manual recovery.
    """
    staging = Path(staging_root).resolve()
    processed = Path(processed_root).resolve()
    backup = (
        Path(backup_root).resolve()
        if backup_root is not None
        else staging.parent / "backup"
    )
    quarantine = backup.parent / "quarantine"
    move = move_func or _move_path

    processed.mkdir(parents=True, exist_ok=True)
    backup.mkdir(parents=True, exist_ok=True)

    actions: list[dict[str, Any]] = []
    try:
        for name in dataset_names:
            staged = staging / name
            target = processed / name
            saved = backup / name
            if not staged.is_dir():
                raise OutputPromotionError(f"Missing staged output: {staged}")
            if saved.exists():
                raise OutputPromotionError(f"Backup path already exists: {saved}")

            action: dict[str, Any] = {
                "name": name,
                "backup_attempted": False,
                "backup_created": False,
                "staged_attempted": False,
                "staged_moved": False,
            }
            actions.append(action)

            if target.exists():
                action["backup_attempted"] = True
                move(target, saved)
                action["backup_created"] = True

            action["staged_attempted"] = True
            move(staged, target)
            action["staged_moved"] = True
            logger.info("Promoted staged output %s to %s", name, target)

        return {
            "promoted": list(dataset_names),
            "backup_root": str(backup),
            "quarantine_root": str(quarantine),
            "actions": actions,
        }
    except Exception as exc:
        rollback = _rollback_actions(actions, processed, backup, quarantine, move)
        raise PromotionRollbackError(exc, rollback) from exc


def remove_run_directory(run_dir: str | Path, interim_root: str | Path) -> None:
    """Delete only one run directory directly beneath ``interim_root``."""
    run = Path(run_dir).resolve()
    interim = Path(interim_root).resolve()
    if run.parent != interim:
        raise OutputPromotionError(
            f"Refusing to delete {run}: it is not a direct child of {interim}"
        )
    if run == interim or run == interim.parent:
        raise OutputPromotionError(f"Refusing to delete protected path: {run}")
    if not run.exists():
        return
    shutil.rmtree(run, onerror=_clear_readonly_and_retry)
    logger.info("Removed run directory %s", run)


def _unique_path(parent: Path, name: str) -> Path:
    """Return a non-existing sibling path under ``parent``."""
    candidate = parent / name
    suffix = 1
    while candidate.exists():
        candidate = parent / f"{name}_{suffix}"
        suffix += 1
    return candidate


def _add_recovery_artifact(
    report: dict[str, Any],
    *,
    dataset: str,
    kind: str,
    path: Path,
    use: str,
) -> None:
    """Add a unique, JSON-serializable manual-recovery artifact entry."""
    artifact = {"dataset": dataset, "kind": kind, "path": str(path), "use": use}
    key = (dataset, kind, str(path))
    existing = {
        (item["dataset"], item["kind"], item["path"])
        for item in report["recovery_artifacts"]
    }
    if key not in existing:
        report["recovery_artifacts"].append(artifact)


def _mark_untrusted(report: dict[str, Any], path: Path) -> None:
    """Record a processed path that must not be used after incomplete rollback."""
    if str(path) not in report["untrusted_processed_paths"]:
        report["untrusted_processed_paths"].append(str(path))


def _rollback_actions(
    actions: list[dict[str, Any]],
    processed: Path,
    backup: Path,
    quarantine: Path,
    move: MoveFunc,
) -> dict[str, Any]:
    """Attempt every applicable rollback action and collect all outcomes."""
    report: dict[str, Any] = {
        "attempted": [],
        "succeeded": [],
        "errors": [],
        "complete": True,
        "untrusted_processed_paths": [],
        "unrestored_datasets": [],
        "recovery_artifacts": [],
        "manual_recovery_note": None,
    }

    for action in reversed(actions):
        name = action["name"]
        target = processed / name
        saved = backup / name

        if action.get("staged_attempted") and target.exists():
            attempt = {
                "action": "quarantine",
                "dataset": name,
                "source": str(target),
            }
            report["attempted"].append(attempt)
            destination = _unique_path(quarantine, name)
            try:
                destination.parent.mkdir(parents=True, exist_ok=True)
                move(target, destination)
                report["succeeded"].append(
                    {**attempt, "destination": str(destination)}
                )
                logger.info("Quarantined %s -> %s", target, destination)
                _add_recovery_artifact(
                    report,
                    dataset=name,
                    kind="quarantine",
                    path=destination,
                    use="Newly promoted output; do not use it as the canonical dataset.",
                )
            except Exception as exc:
                report["errors"].append(
                    {
                        **attempt,
                        "destination": str(destination),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                logger.exception("Could not quarantine %s", target)
                _mark_untrusted(report, target)
                if saved.exists():
                    _add_recovery_artifact(
                        report,
                        dataset=name,
                        kind="backup",
                        path=saved,
                        use=(
                            "Previous output backup; remove the untrusted "
                            "processed path, then restore this backup."
                        ),
                    )

        if action.get("backup_attempted") and saved.exists():
            attempt = {"action": "restore", "dataset": name, "source": str(saved)}
            report["attempted"].append(attempt)
            destination = target
            nested_restore = False
            try:
                if target.exists():
                    destination = _unique_path(
                        target, "_partial_after_failed_promotion"
                    )
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    nested_restore = True
                move(saved, destination)
                report["succeeded"].append(
                    {**attempt, "destination": str(destination)}
                )
                logger.info("Restored %s -> %s", saved, destination)
                if nested_restore:
                    _mark_untrusted(report, target)
                    _add_recovery_artifact(
                        report,
                        dataset=name,
                        kind="partial_restore",
                        path=destination,
                        use=(
                            "Previous output recovered under a nested path; move "
                            "it to the canonical processed path after removing "
                            "the untrusted target."
                        ),
                    )
                else:
                    _add_recovery_artifact(
                        report,
                        dataset=name,
                        kind="restored_backup",
                        path=destination,
                        use="Previous output restored to the canonical path.",
                    )
            except Exception as exc:
                report["errors"].append(
                    {
                        **attempt,
                        "destination": str(destination),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                logger.exception("Could not restore %s", saved)
                if name not in report["unrestored_datasets"]:
                    report["unrestored_datasets"].append(name)
                if target.exists():
                    _mark_untrusted(report, target)
                _add_recovery_artifact(
                    report,
                    dataset=name,
                    kind="backup",
                    path=saved,
                    use=(
                        "Previous output backup; restore it manually after "
                        "resolving the affected processed path."
                    ),
                )

    report["complete"] = not report["errors"]
    if report["untrusted_processed_paths"] or report["unrestored_datasets"]:
        report["manual_recovery_note"] = (
            "Incomplete rollback: the listed processed paths (normally "
            "data/processed/<dataset>) cannot be trusted. Remove or quarantine "
            "them and recover previous outputs from the listed backup, "
            "quarantine or partial-restore artifacts before using the data."
        )
    else:
        report["manual_recovery_note"] = (
            "No manual recovery required; all applicable rollback actions succeeded."
        )
    return report


def _move_path(source: Path, destination: Path) -> None:
    """Move a file or directory, creating the destination parent."""
    if not source.exists():
        raise FileNotFoundError(f"Cannot move missing path: {source}")
    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(destination))


def _clear_readonly_and_retry(
    func: Callable[[str], None],
    path: str,
    _exc_info: Any,
) -> None:
    """Windows-safe rmtree error handler for read-only files."""
    os.chmod(path, stat.S_IWRITE)
    func(path)
