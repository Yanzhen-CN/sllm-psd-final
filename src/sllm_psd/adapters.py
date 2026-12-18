from __future__ import annotations

import os
import sys
from pathlib import Path

from .config import RunSpec


DEFAULT_DRAFT_MODELS = {
    "dflash": "z-lab/Qwen3-8B-DFlash-b16",
    "dspark": "UIUC-SSAIL/Qwen3-8B-Markov-b16",
    "xpress": "UIUC-SSAIL/Qwen3-8B-XPress-b16",
}


def build_xpress_vllm_command(root: Path, spec: RunSpec) -> tuple[list[str], Path, dict[str, str]]:
    script = root / "third_party" / "xPress" / "vllm_xpress" / "bench_vllm_accept.py"
    command = [
        sys.executable,
        str(script),
        "--model",
        spec.model,
        "--dataset",
        spec.dataset,
        "--max-samples",
        str(spec.max_samples),
        "--max-new-tokens",
        str(spec.max_new_tokens),
        "--temperature",
        str(spec.temperature),
        "--batch-size",
        str(spec.batch_size),
        "--gpu-memory-utilization",
        str(spec.gpu_memory_utilization),
    ]
    if spec.method == "ar":
        command.append("--no-spec")
    else:
        command.extend(
            [
                "--method",
                spec.method,
                "--draft-model",
                DEFAULT_DRAFT_MODELS[spec.method],
                "--num-speculative-tokens",
                str(spec.num_speculative_tokens),
            ]
        )
    if spec.method == "xpress" and spec.xpress_num_passes is not None:
        command.extend(["--num-passes", str(spec.xpress_num_passes)])

    environment = os.environ.copy()
    if spec.data_dir is not None:
        directory = Path(spec.data_dir)
        if not directory.is_absolute():
            directory = root / directory
        command[1:2] = ["-m", "sllm_psd.benchmark"]
        command.extend(["--data-dir", str(directory), "--split", spec.dataset_split,
                        "--seed", str(spec.seed)])
    environment.setdefault("FLASHINFER_DISABLE_VERSION_CHECK", "1")
    if spec.cuda_visible_devices is not None:
        environment["CUDA_VISIBLE_DEVICES"] = spec.cuda_visible_devices
    return command, root if spec.data_dir else script.parent, environment
