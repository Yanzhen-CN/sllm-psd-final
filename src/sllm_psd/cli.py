from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .config import ExperimentConfig
from .data import prepare_data
from .doctor import inspect_environment
from .runner import execute_run, load_results, plan_runs


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sllm-psd")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("doctor", help="Check pinned sources and GPU runtime prerequisites")

    prepare = subparsers.add_parser("prepare-data", help="Download locked datasets and freeze splits")
    prepare.add_argument("--output", type=Path, default=Path("data/benchmark-v1"))
    prepare.add_argument("--seed", type=int, default=0)

    plan = subparsers.add_parser("plan", help="Expand a TOML experiment into commands")
    plan.add_argument("--config", type=Path, required=True)
    plan.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    run = subparsers.add_parser("run", help="Execute an experiment matrix sequentially")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--keep-going", action="store_true")

    summarize = subparsers.add_parser("summarize", help="Create a CSV from run metadata")
    summarize.add_argument("--results-dir", type=Path, default=Path("results/runs"))
    summarize.add_argument("--output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = project_root()
    if args.command == "prepare-data":
        output = args.output if args.output.is_absolute() else root / args.output
        manifest = prepare_data(root, output, args.seed)
        print(json.dumps({"directory": str(output), "counts": {
            key: entry["count"] for key, entry in manifest["files"].items()
        }}, indent=2))
        return 0
    if args.command == "doctor":
        report = inspect_environment(root)
        print(json.dumps(report, indent=2))
        return 0 if report["gpu_run_ready"] else 1
    if args.command in {"plan", "run"}:
        config = ExperimentConfig.load(args.config)
        planned = plan_runs(root, config.expand())
        if args.command == "plan" or args.dry_run:
            if getattr(args, "json", False):
                print(
                    json.dumps(
                        [
                            {
                                "spec": item.spec.as_dict(),
                                "command": item.command,
                                "cwd": str(item.cwd),
                            }
                            for item in planned
                        ],
                        indent=2,
                    )
                )
            else:
                for index, item in enumerate(planned, start=1):
                    print(f"[{index}/{len(planned)}] {item.spec.key}")
                    print(f"  {item.display_command()}")
            return 0

        failures = 0
        for index, item in enumerate(planned, start=1):
            print(f"[{index}/{len(planned)}] running {item.spec.key}", flush=True)
            result = execute_run(root, item, order_index=index)
            print(f"  {result['status']} ({result.get('duration_seconds', 0):.1f}s)", flush=True)
            if result["status"] != "succeeded":
                failures += 1
                if not args.keep_going:
                    break
        return 1 if failures else 0
    if args.command == "summarize":
        results_dir = (
            args.results_dir if args.results_dir.is_absolute() else root / args.results_dir
        )
        records = load_results(results_dir)
        rows = [_summary_row(record) for record in records]
        fieldnames = [
            "experiment",
            "dataset",
            "method",
            "xpress_num_passes",
            "repetition",
            "status",
            "tokens_per_second",
            "acceptance_length",
            "generated_tokens",
            "wall_seconds",
            "run_path",
        ]
        output = args.output
        if output:
            output = output if output.is_absolute() else root / output
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            print(output)
        else:
            writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return 0
    raise AssertionError(f"Unhandled command: {args.command}")


def _summary_row(record: dict) -> dict:
    spec = record.get("spec", {})
    metrics = record.get("metrics", {})
    return {
        "experiment": spec.get("experiment"),
        "dataset": spec.get("dataset"),
        "method": spec.get("method"),
        "xpress_num_passes": spec.get("xpress_num_passes"),
        "repetition": spec.get("repetition"),
        "status": record.get("status"),
        "tokens_per_second": metrics.get("tokens_per_second"),
        "acceptance_length": metrics.get("acceptance_length"),
        "generated_tokens": metrics.get("generated_tokens"),
        "wall_seconds": metrics.get("wall_seconds"),
        "run_path": record.get("run_path"),
    }


if __name__ == "__main__":
    raise SystemExit(main())
