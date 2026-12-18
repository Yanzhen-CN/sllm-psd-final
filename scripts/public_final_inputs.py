"""Portable inputs: fetch only frozen prompt identities, verify all expected hashes.

No historical manifests are manufactured. The original snapshot loader remains
available for the original data layout. The portable path is a separate,
prompt-equivalent reconstruction of the selected inputs from pinned public data.
"""
import hashlib
import json
from pathlib import Path

NAME = "final-inputs-v1.json"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def frozen(root):
    root = Path(root)
    selection_path = root / "experiments/expanded-profile-selection.json"
    selection = read_json(selection_path)
    cohort_path = root / "experiments/serving-cohort-256-20261206.json"
    cohort = read_json(cohort_path)
    dev_path = root / "experiments/gcp-scheduler-cohort-20261119.json"
    dev = read_json(dev_path)
    if sha(selection_path.read_bytes()) != cohort["source_selection_sha256"]:
        raise ValueError("Frozen source selection changed")
    crlf = dev_path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    if sha(crlf) != cohort["development_cohort_sha256"]:
        raise ValueError("Frozen development cohort changed")
    for row in dev["main"] + dev["engineering"]:
        if sha(row["prompt"].encode()) != row["prompt_sha256"]:
            raise ValueError("Development prompt hash mismatch")
    serving = cohort["requests"]
    forbidden = {r["prompt_sha256"] for g, rows in selection["groups"].items() if g != "main" for r in rows}
    forbidden.update(r["prompt_sha256"] for r in dev["main"])
    if (len(serving) != 256 or len({r["id"] for r in serving}) != 256
            or len({r["prompt_sha256"] for r in serving}) != 256
            or any(r["prompt_sha256"] in forbidden for r in serving)
            or any(sum(r["task"] == task for r in serving) != 128 for task in ("gsm8k", "mbpp"))):
        raise ValueError("Invalid frozen serving cohort")
    screen_contract = read_json(root / "experiments/paper-baseline-resources-contract.json")
    main = [r for r in selection["groups"]["main"] if r["batch"] == 0]
    screen = [next(r for r in main if r["id"] == ident) for ident in screen_contract["requests"]]
    engineering = selection["groups"]["engineering"]
    if len(screen) != 8 or len(engineering) != 2:
        raise ValueError("Invalid frozen paper-baseline cohort")
    return cohort_path, serving, screen, engineering


def materialize(root, data_root):
    """Read and validate a portable input artifact against the committed identities."""
    root, data_root = Path(root), Path(data_root)
    cohort_path, serving, screen, engineering = frozen(root)
    result = read_json(data_root / NAME)
    if (result["schema_version"] != 1 or result["cohort_sha256"] != sha(cohort_path.read_bytes())
            or result["selection_sha256"] != sha((root / "experiments/expanded-profile-selection.json").read_bytes())
            or result["dataset_lock_sha256"] != sha((root / "datasets.lock.json").read_bytes())
            or result["full_identity_sha256"] != sha((root / "experiments/mbpp-full-source-identity.json").read_bytes())):
        raise ValueError("Portable input provenance differs")
    def restore(expected, actual):
        if len(expected) != len(actual):
            raise ValueError("Portable input count mismatch")
        out = []
        for entry, row in zip(expected, actual):
            if set(row) != {"id", "prompt"} or row["id"] != entry["id"] or sha(row["prompt"].encode()) != entry["prompt_sha256"]:
                raise ValueError("Portable input ID/order/prompt hash mismatch: " + entry["id"])
            out.append(dict(entry, prompt=row["prompt"]))
        return out
    return (restore(serving, result["serving"]), restore(screen, result["screen"]),
            restore(engineering, result["engineering"]), sha(cohort_path.read_bytes()))
