from __future__ import annotations

import hashlib
import json
from importlib.metadata import version
from pathlib import Path


BOX_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


def normalize(name: str, split: str, index: int, row: dict) -> dict:
    if name == "gsm8k":
        prompt = row["question"] + BOX_SUFFIX
        reference = {"answer": row["answer"]}
        source_id = str(index)
    elif name == "mbpp":
        prompt = row["prompt"]
        reference = {key: row[key] for key in ("code", "test_list", "test_imports") if key in row}
        source_id = str(row["task_id"])
    else:
        raise ValueError(f"Unsupported dataset: {name}")
    return {"id": f"{name}/{split}/{source_id}", "prompt": prompt, "reference": reference}


def ordered(rows: list[dict], seed: int) -> list[dict]:
    return sorted(rows, key=lambda row: hashlib.sha256(
        f"{seed}:{row['id']}".encode("utf-8")
    ).hexdigest())


def partition(train: list[dict], dev: list[dict], test: list[dict], *, seed: int,
              size: int = 32, calibration_size: int = 64,
              shared_train: bool = False) -> dict[str, list[dict]]:
    # Exclude exact prompt leakage before constructing non-test tuning subsets.
    test_prompts = {row["prompt"] for row in test}
    dev = ordered([row for row in dev if row["prompt"] not in test_prompts], seed)
    tuning = dev[:size]
    used_prompts = test_prompts | {row["prompt"] for row in tuning}
    train = ordered([row for row in train if row["prompt"] not in used_prompts], seed)
    if len(tuning) != size or len(train) < calibration_size:
        raise ValueError("Not enough disjoint development/calibration records")
    calibration = train[:calibration_size]
    result = {"dev": tuning, "calibration": calibration, "test": test,
              "smoke": tuning[:8], "train": train[calibration_size:]}
    if not shared_train:
        result["validation_unused"] = dev[size:]
    return result


def prepare_data(root: Path, output: Path, seed: int = 0) -> dict:
    from datasets import load_dataset

    lock = json.loads((root / "datasets.lock.json").read_text(encoding="utf-8"))
    if output.exists():
        raise FileExistsError(f"Snapshot already exists: {output}; use a new directory")
    prepared = {}
    for name, source in lock["datasets"].items():
        loaded = load_dataset(source["repo"], source["config"], revision=source["revision"])
        rows = {split: [normalize(name, split, i, dict(row)) for i, row in enumerate(loaded[split])]
                for split in {"train", "test", source["development_split"]}}
        prepared[name] = partition(rows["train"], rows[source["development_split"]],
                                   rows["test"], seed=seed,
                                   shared_train=source["development_split"] == "train")
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"schema_version": 1, "seed": seed, "datasets_version": version("datasets"),
                "protocol": "xpress-turn1-nonthinking-v1", "sources": lock["datasets"], "files": {}}
    for name, partitions in prepared.items():
        for split, rows in partitions.items():
            filename = f"{name}.{split}.jsonl"
            payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
            content = payload.encode("utf-8")
            (output / filename).write_bytes(content)
            manifest["files"][f"{name}/{split}"] = {
                "path": filename, "count": len(rows), "sha256": hashlib.sha256(content).hexdigest(),
                "ids": [row["id"] for row in rows],
            }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_prepared(directory: Path, name: str, split: str, limit: int) -> tuple[list[dict], dict]:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["files"][f"{name}/{split}"]
    path = (directory / entry["path"]).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise ValueError("Dataset file must stay inside snapshot directory")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
        raise ValueError(f"Dataset checksum mismatch: {path}")
    # JSONL records are LF-delimited. str.splitlines also splits valid Unicode
    # characters (e.g. U+2028) inside a JSON string and corrupts intact records.
    rows = [json.loads(line) for line in payload.decode("utf-8").split("\n") if line.strip()]
    if len(rows) != entry["count"] or [row["id"] for row in rows] != entry["ids"]:
        raise ValueError("Dataset count/IDs mismatch")
    if not rows or limit == 0 or limit < -1:
        raise ValueError("Dataset must be nonempty; max_samples must be -1 or positive")
    return (rows if limit == -1 else rows[:limit]), manifest
