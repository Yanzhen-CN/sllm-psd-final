"""Reconstruct only the required inputs from the pinned public benchmark revisions."""
import argparse
import json
from pathlib import Path

from public_final_inputs import NAME, frozen, materialize, sha, read_json
from sllm_psd.data import BOX_SUFFIX


def resolve(entry, data):
    task, split, ident = entry["id"].split("/")
    if task == "gsm8k":
        row = data[("gsm8k", "original")]["train"][int(ident)]
        prompt = row["question"] + BOX_SUFFIX
    elif task == "mbpp":
        source = entry["dataset_source"]
        prepared_split = entry["split"]
        # Historical "calibration" is derived from original training rows.
        split = "validation" if prepared_split == "validation_unused" else "train"
        matches = [r for r in data[(task, source)][split] if str(r["task_id"]) == ident]
        if len(matches) != 1:
            raise ValueError("Missing or duplicate source task ID: " + entry["id"])
        prompt = matches[0]["text" if source == "full" else "prompt"]
    else:
        raise ValueError("Unknown benchmark")
    if sha(prompt.encode()) != entry["prompt_sha256"]:
        raise ValueError("Source prompt differs: " + entry["id"])
    return {"id": entry["id"], "prompt": prompt}


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError("Use a new data output directory")
    from datasets import load_dataset
    root = a.root.resolve()
    cohort_path, serving, screen, engineering = frozen(root)
    lock = read_json(root / "datasets.lock.json")["datasets"]
    full = read_json(root / "experiments/mbpp-full-source-identity.json")
    # Never download private data or select new prompts. No test split is used.
    data = {}
    for task, source, spec, splits in (
        ("gsm8k", "original", lock["gsm8k"], ("train",)),
        ("mbpp", "original", lock["mbpp"], ("train",)),
        ("mbpp", "full", full, ("train", "validation")),
    ):
        data[(task, source)] = {split: load_dataset(spec["repo"], spec["config"], revision=spec["revision"], split=split, token=False)
                                for split in splits}
    result = dict(schema_version=1, cohort_sha256=sha(cohort_path.read_bytes()),
                  selection_sha256=sha((root / "experiments/expanded-profile-selection.json").read_bytes()),
                  dataset_lock_sha256=sha((root / "datasets.lock.json").read_bytes()),
                  full_identity_sha256=sha((root / "experiments/mbpp-full-source-identity.json").read_bytes()),
                  serving=[resolve(r, data) for r in serving],
                  screen=[resolve(r, data) for r in screen],
                  engineering=[resolve(r, data) for r in engineering])
    a.output.mkdir(parents=True, exist_ok=False)
    with (a.output / NAME).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
        f.write("\n")
    materialize(root, a.output)
    print("Verified 256 serving, 8 screening and 2 engineering prompts against frozen hashes.")


if __name__ == "__main__":
    main()
