"""Check compact final evidence, without GPU or third-party packages.

This validates arithmetic on archived aggregates, not raw inference or statistical significance.
"""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "presentation" / "data"
SUMMARIES = ROOT / "results" / "summaries"


def read_csv(name):
    with (DATA / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def close(actual, expected, label):
    if not math.isclose(float(actual), float(expected), rel_tol=1e-9, abs_tol=1e-8):
        raise ValueError(f"{label}: {actual} != {expected}")


def main():
    b1 = read_csv("b1.csv")
    if len(b1) != 6:
        raise ValueError("Expected six B1 package/task rows")
    seen = set()
    for row in b1:
        task, method, job = row["dataset"], row["method"], row["job"]
        if (task, method) in seen:
            raise ValueError("Duplicate B1 row")
        seen.add((task, method))
        audit = json.loads((SUMMARIES / f"native-profile-{task}-{job}" / "audit.json").read_text())
        if not audit["passed"] or audit["device"] != row["gpu"]:
            raise ValueError(f"Unmatched audit: {task} {method}")
        r = audit["results"][f"{task}|{method}"]
        for col, key in (("prompts", "unique_requests"), ("resource_prompts", "resource_subset_N"),
                         ("seconds", "mean_request_seconds"), ("tps", "pooled_tokens_per_second")):
            close(row[col], r[key], f"{task} {method} {col}")
        close(row["gflops_token"], r["supported_flops_per_useful_token"] / 1e9, "GFLOPs/token")
        print(f"{task:6s} {method:14s} {float(row['tps']):7.2f} tok/s, {float(row['gflops_token']):5.2f} counted GFLOPs/token")

    rows = read_csv("online.csv")
    groups = {}
    for r in rows:
        key = (r["dataset"], r["ratio"])
        methods = groups.setdefault(key, {})
        if r["method"] in methods:
            raise ValueError(f"Duplicate serving row: {key}")
        methods[r["method"]] = r
    expected = {(task, ratio) for task in ("gsm8k", "mbpp") for ratio in ("64 : 64", "32 : 96", "16 : 112", "8 : 120")}
    if set(groups) != expected:
        raise ValueError("Unexpected serving cohort coverage")
    for (task, ratio), methods in groups.items():
        if set(methods) != {"xp", "ds", "adaptive"}:
            raise ValueError("Missing matched policy")
        ref = methods["xp"]
        h0, o0 = float(ref["H"]), float(ref["O"])
        for r in methods.values():
            if r["job"] != ref["job"]:
                raise ValueError("Unmatched job")
            h, o = float(r["H"]), float(r["O"])
            for col, value in (("H_pct", 100 * (h / h0 - 1)), ("O_pct", 100 * (o / o0 - 1)),
                               ("total_pct", 100 * ((h + o) / (h0 + o0) - 1))):
                close(r[col], value, f"{task} {ratio} {r['method']} {col}")
        a = methods["adaptive"]
        print(f"{task:6s} {ratio:8s} H {float(a['H_pct']):+6.2f}% O {float(a['O_pct']):+6.2f}% total {float(a['total_pct']):+6.2f}%")
    print("PASS: six B1 audit rows and 24 serving policy rows; archived aggregates only.")


if __name__ == "__main__":
    main()
