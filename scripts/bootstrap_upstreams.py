from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def git(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=cwd, text=True, capture_output=True, check=False)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clone-missing", action="store_true")
    args = parser.parse_args()
    lock = json.loads((ROOT / "repos.lock.yaml").read_text(encoding="utf-8"))
    failures = 0
    for repository in lock["repositories"]:
        checkout = ROOT / repository["local_path"]
        if not checkout.exists() and args.clone_missing:
            result = git("clone", "--filter=blob:none", repository["url"], str(checkout))
            if result.returncode != 0:
                print(f"FAIL {repository['name']}: {result.stderr.strip()}")
                failures += 1
                continue
            result = git("checkout", "--detach", repository["commit"], cwd=checkout)
            if result.returncode != 0:
                print(f"FAIL {repository['name']}: {result.stderr.strip()}")
                failures += 1
                continue
        if not checkout.exists():
            print(f"MISSING {repository['name']}: {checkout}")
            failures += 1
            continue
        result = git("rev-parse", "HEAD", cwd=checkout)
        actual = result.stdout.strip() if result.returncode == 0 else None
        if actual != repository["commit"]:
            print(f"MISMATCH {repository['name']}: expected {repository['commit']}, got {actual}")
            failures += 1
        else:
            print(f"OK {repository['name']} {actual}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
