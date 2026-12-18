from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def inspect_environment(root: Path) -> dict[str, Any]:
    lock_path = root / "repos.lock.yaml"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    repositories = []
    for repository in lock["repositories"]:
        checkout = root / repository["local_path"]
        actual_commit = _git_commit(checkout) if checkout.exists() else None
        repositories.append(
            {
                "name": repository["name"],
                "path": str(checkout),
                "expected_commit": repository["commit"],
                "actual_commit": actual_commit,
                "ready": actual_commit == repository["commit"],
            }
        )

    nvidia_smi = shutil.which("nvidia-smi")
    gpu = None
    if nvidia_smi:
        result = subprocess.run(
            [nvidia_smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
            capture_output=True,
            check=False,
        )
        gpu = result.stdout.strip() if result.returncode == 0 else None

    anchor_script = root / "third_party" / "xPress" / "vllm_xpress" / "bench_vllm_accept.py"
    runtime = subprocess.run(
        [sys.executable, "-c", "import torch; from vllm import LLM; "
         "from vllm.v1.worker.gpu.spec_decode.xpress.speculator import XPressSpeculator; "
         "assert torch.cuda.is_available(), 'CUDA unavailable'"],
        text=True, capture_output=True, check=False,
    )
    ready = (platform.system() == "Linux" and gpu is not None and anchor_script.is_file()
             and all(repo["ready"] for repo in repositories) and runtime.returncode == 0)
    return {
        "platform": platform.platform(),
        "linux": platform.system() == "Linux",
        "nvidia_smi": nvidia_smi,
        "gpu": gpu,
        "anchor_script": str(anchor_script),
        "anchor_script_exists": anchor_script.is_file(),
        "repositories": repositories,
        "patched_runtime_importable": runtime.returncode == 0,
        "runtime_diagnostic": runtime.stderr.strip()[-2000:],
        "checkpoint_access_checked": False,
        "gpu_run_ready": ready,
    }


def _git_commit(path: Path) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        text=True,
        capture_output=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None
