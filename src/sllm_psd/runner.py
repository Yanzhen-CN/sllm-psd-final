from __future__ import annotations

import json
import platform
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .adapters import build_xpress_vllm_command
from .config import RunSpec
from .metrics import parse_xpress_stdout


@dataclass(frozen=True)
class PlannedRun:
    spec: RunSpec
    command: list[str]
    cwd: Path
    environment: dict[str, str]

    def display_command(self) -> str:
        return shlex.join(self.command)


def plan_runs(root: Path, specs: list[RunSpec]) -> list[PlannedRun]:
    planned: list[PlannedRun] = []
    for spec in specs:
        command, cwd, environment = build_xpress_vllm_command(root, spec)
        planned.append(PlannedRun(spec, command, cwd, environment))
    return planned


def execute_run(root: Path, planned: PlannedRun, order_index: int | None = None) -> dict[str, Any]:
    started_at = datetime.now(UTC)
    timestamp = started_at.strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = (
        root
        / "results"
        / "runs"
        / planned.spec.experiment
        / f"{timestamp}-{planned.spec.key}"
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    metadata = {
        "schema_version": 1,
        "status": "running",
        "started_at": started_at.isoformat(),
        "order_index": order_index,
        "spec": planned.spec.as_dict(),
        "command": planned.command,
        "cwd": str(planned.cwd),
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
        },
        "sources": _source_revisions(root),
    }
    _write_json(run_dir / "run.json", metadata)

    environment = planned.environment | {"SLLM_PSD_RUN_DIR": str(run_dir)}
    completed = subprocess.run(
        planned.command,
        cwd=planned.cwd,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    (run_dir / "stdout.log").write_text(completed.stdout, encoding="utf-8")
    (run_dir / "stderr.log").write_text(completed.stderr, encoding="utf-8")

    metrics_path = run_dir / "metrics.json"
    metrics = (json.loads(metrics_path.read_text(encoding="utf-8"))
               if metrics_path.exists() else parse_xpress_stdout(completed.stdout))
    finished_at = datetime.now(UTC)
    metadata.update(
        {
            "status": "succeeded" if completed.returncode == 0 and (
                not planned.spec.data_dir or metrics_path.exists()
            ) else "failed",
            "returncode": completed.returncode,
            "finished_at": finished_at.isoformat(),
            "duration_seconds": (finished_at - started_at).total_seconds(),
            "metrics": metrics,
        }
    )
    _write_json(run_dir / "run.json", metadata)
    return metadata


def load_results(results_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not results_dir.exists():
        return records
    for path in sorted(results_dir.rglob("run.json")):
        with path.open("r", encoding="utf-8") as handle:
            record = json.load(handle)
        record["run_path"] = str(path.parent)
        records.append(record)
    return records


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _source_revisions(root: Path) -> list[dict[str, Any]]:
    lock_path = root / "repos.lock.yaml"
    with lock_path.open("r", encoding="utf-8") as handle:
        lock = json.load(handle)
    sources = []
    for repository in lock["repositories"]:
        checkout = root / repository["local_path"]
        actual = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"],
                                text=True, capture_output=True, check=False)
        dirty = subprocess.run(["git", "-C", str(checkout), "status", "--porcelain"],
                               text=True, capture_output=True, check=False)
        sources.append({
            "name": repository["name"],
            "url": repository["url"],
            "commit": repository["commit"],
            "license": repository["license"],
            "actual_commit": actual.stdout.strip() if actual.returncode == 0 else None,
            "dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else None,
        })
    return sources
