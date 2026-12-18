from __future__ import annotations

import hashlib
import json
import random
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SUPPORTED_DATASETS = {"gsm8k", "mbpp"}
SUPPORTED_METHODS = {"ar", "dflash", "dspark", "xpress"}


@dataclass(frozen=True)
class RunSpec:
    experiment: str
    adapter: str
    dataset: str
    method: str
    repetition: int
    model: str
    max_samples: int
    max_new_tokens: int
    temperature: float
    batch_size: int
    num_speculative_tokens: int
    gpu_memory_utilization: float
    xpress_num_passes: int | None
    cuda_visible_devices: str | None
    data_dir: str | None = None
    dataset_split: str = "dev"
    seed: int = 0

    @property
    def key(self) -> str:
        payload = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]
        passes = f"-r{self.xpress_num_passes}" if self.xpress_num_passes is not None else ""
        return f"{self.dataset}-{self.method}{passes}-rep{self.repetition}-{digest}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "experiment": self.experiment,
            "adapter": self.adapter,
            "dataset": self.dataset,
            "method": self.method,
            "repetition": self.repetition,
            "model": self.model,
            "max_samples": self.max_samples,
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "batch_size": self.batch_size,
            "num_speculative_tokens": self.num_speculative_tokens,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "xpress_num_passes": self.xpress_num_passes,
            "cuda_visible_devices": self.cuda_visible_devices,
            "data_dir": self.data_dir,
            "dataset_split": self.dataset_split,
            "seed": self.seed,
        }


@dataclass(frozen=True)
class ExperimentConfig:
    path: Path
    name: str
    adapter: str
    datasets: tuple[str, ...]
    methods: tuple[str, ...]
    repetitions: int
    benchmark: dict[str, Any]
    sweep: dict[str, Any]
    environment: dict[str, Any]
    order_seed: int | None = None

    @classmethod
    def load(cls, path: Path) -> "ExperimentConfig":
        resolved = path.resolve()
        with resolved.open("rb") as handle:
            data = tomllib.load(handle)

        experiment = data.get("experiment", {})
        benchmark = data.get("benchmark", {})
        sweep = data.get("sweep", {})
        environment = data.get("environment", {})
        config = cls(
            path=resolved,
            name=_required_string(experiment, "name"),
            adapter=str(experiment.get("adapter", "xpress_vllm")),
            datasets=tuple(experiment.get("datasets", ())),
            methods=tuple(experiment.get("methods", ())),
            repetitions=int(experiment.get("repetitions", 1)),
            benchmark=dict(benchmark),
            sweep=dict(sweep),
            environment=dict(environment),
            order_seed=(int(experiment["order_seed"]) if "order_seed" in experiment else None),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if self.adapter != "xpress_vllm":
            raise ValueError(f"Unsupported adapter: {self.adapter!r}")
        if not self.datasets:
            raise ValueError("experiment.datasets cannot be empty")
        unknown_datasets = set(self.datasets) - SUPPORTED_DATASETS
        if unknown_datasets:
            raise ValueError(f"Unsupported datasets: {sorted(unknown_datasets)}")
        if not self.methods:
            raise ValueError("experiment.methods cannot be empty")
        unknown_methods = set(self.methods) - SUPPORTED_METHODS
        if unknown_methods:
            raise ValueError(f"Unsupported methods: {sorted(unknown_methods)}")
        if self.repetitions < 1:
            raise ValueError("experiment.repetitions must be >= 1")
        passes = self.sweep.get("xpress_num_passes", [])
        if passes and "xpress" not in self.methods:
            raise ValueError("xpress_num_passes requires xpress in experiment.methods")
        if any(int(value) < 0 for value in passes):
            raise ValueError("xpress_num_passes values must be >= 0")
        if int(self.benchmark.get("batch_size", 1)) != 1:
            raise ValueError("Primary experiments require batch_size=1")
        if int(self.benchmark.get("max_samples", 128)) == 0 or int(
            self.benchmark.get("max_samples", 128)
        ) < -1:
            raise ValueError("max_samples must be -1 (full) or positive")
        if self.benchmark.get("data_dir") and float(self.benchmark.get("temperature", 0)) != 0:
            raise ValueError("Prepared vLLM benchmark currently supports greedy temperature=0 only")

    def expand(self) -> list[RunSpec]:
        model = str(self.benchmark.get("model", "Qwen/Qwen3-8B"))
        passes = tuple(int(value) for value in self.sweep.get("xpress_num_passes", ()))
        specs: list[RunSpec] = []
        for repetition in range(1, self.repetitions + 1):
            for dataset in self.datasets:
                for method in self.methods:
                    method_passes: tuple[int | None, ...] = (
                        passes if method == "xpress" and passes else (None,)
                    )
                    for num_passes in method_passes:
                        specs.append(
                            RunSpec(
                                experiment=self.name,
                                adapter=self.adapter,
                                dataset=dataset,
                                method=method,
                                repetition=repetition,
                                model=model,
                                max_samples=int(self.benchmark.get("max_samples", 128)),
                                max_new_tokens=int(self.benchmark.get("max_new_tokens", 2048)),
                                temperature=float(self.benchmark.get("temperature", 0.0)),
                                batch_size=int(self.benchmark.get("batch_size", 1)),
                                num_speculative_tokens=int(
                                    self.benchmark.get("num_speculative_tokens", 15)
                                ),
                                gpu_memory_utilization=float(
                                    self.benchmark.get("gpu_memory_utilization", 0.85)
                                ),
                                xpress_num_passes=num_passes,
                                cuda_visible_devices=_optional_string(
                                    self.environment.get("cuda_visible_devices")
                                ),
                                data_dir=_optional_string(self.benchmark.get("data_dir")),
                                dataset_split=str(self.benchmark.get("dataset_split", "dev")),
                                seed=int(self.benchmark.get("seed", 0)),
                            )
                        )
        if self.order_seed is not None:
            shuffled = []
            for repetition in range(1, self.repetitions + 1):
                group = [spec for spec in specs if spec.repetition == repetition]
                random.Random(self.order_seed + repetition).shuffle(group)
                shuffled.extend(group)
            specs = shuffled
        return specs


def _required_string(mapping: dict[str, Any], key: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value.strip()


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None
