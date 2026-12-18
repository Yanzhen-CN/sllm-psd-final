"""Acquire/check pinned model bytes and produce the local scheduler asset receipt."""
import argparse
import hashlib
import json
from pathlib import Path
from sllm_psd.pinned_asset_cache import acquire, verify_ready


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--receipt", type=Path, required=True)
    a = p.parse_args()
    if a.receipt.exists():
        raise FileExistsError("Preserve existing receipt")
    a.receipt.parent.mkdir(parents=True, exist_ok=True)
    plan = a.root / "experiments/expanded-asset-plan.json"
    acquire(a.cache, plan, a.receipt.with_suffix(".acquisition.jsonl"))
    paths, checks = verify_ready(a.cache, plan)
    with a.receipt.open("x", encoding="utf-8") as f:
        json.dump(dict(passed=True, paths=paths, verified=checks,
                       plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),
                       scope="Byte-verified public checkpoints, not a GPU execution result"), f, indent=2)
        f.write("\n")
    print("Verified checkpoint bytes; local receipt:", a.receipt)


if __name__ == "__main__":
    main()
