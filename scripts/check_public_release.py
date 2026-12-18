"""CPU verification of the public prompt, archived audit and compute identities."""
import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean
from public_final_inputs import frozen

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_bytes())


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main():
    _, serving, screen, engineering = frozen(ROOT)
    assert (len(serving), len(screen), len(engineering)) == (256, 8, 2)
    print("PASS: frozen prompt identities, counts and development hashes.")
    base = ROOT / "results/summaries"
    audits = list((base / "final-pre-math-20261213").glob("*-timing-audit.json"))
    audits.append(base / "full-b8-14372456/timing-audit.json")
    means = csv_rows(ROOT / "presentation/data/online.csv")
    finite = csv_rows(ROOT / "presentation/data/b8_cohort.csv")
    checked = 0
    timings = []
    for path in audits:
        a = read(path)
        assert a["passed"]
        rows = a["summary"]
        if a["kind"] == "sweep":
            for method in ("xp", "ds", "adaptive"):
                matched = [x for x in means if x["dataset"] == a["dataset"] and int(x["ratio"].split(":")[0]) == a["high"] and x["method"] == method]
                actual = [x for x in rows if x["method"] == method]
                assert len(matched) == 1 and len(actual) == 3
                for col, group in (("H", "protected"), ("O", "ordinary")):
                    val = mean(x["summary"]["classes"][group]["window_tokens_per_second"] for x in actual)
                    assert isclose(val, float(matched[0][col]), abs_tol=1e-8)
                    checked += 1
        elif a["kind"] == "profile":
            for x in rows:
                s = x["summary"]
                duration = s["end"] - s["start"]
                match = [q for q in finite if q["dataset"] == a["dataset"] and q["method"] == x["method"] and int(q["repeat"]) == x["repeat"]]
                assert len(match) == 1 and isclose(duration, float(match[0]["cohort_seconds"]))
                assert isclose(s["classes"]["ordinary"]["window_tokens_per_second"], float(match[0]["tokens_per_second"]))
                timings.append(duration)
    assert checked == 30 and len(timings) == 12
    assert isclose(sum(timings) / 3600, .300455, abs_tol=1e-6)
    print("PASS: 30 original online class means and 12 finite B8 trials.")
    jobs = {}
    for q in csv_rows(base / "compute-registry.csv"):
        if q["gpus"] and q["elapsed_seconds"]:
            seconds = float(q["gpus"]) * float(q["elapsed_seconds"])
            if seconds > 0:
                assert jobs.setdefault(q["job_id"], seconds) == seconds
    assert len(jobs) == 47 and isclose(sum(jobs.values()) / 3600, 24.119167, abs_tol=1e-6)
    wheels = read(base / "iterations/R32/preregistered/runtime-wheels.json")["wheels"]
    requirements = (ROOT / "requirements-gpu.txt").read_text()
    assert len(wheels) == 96 and all(x["sha256"] in requirements for x in wheels)
    print("PASS: 47 deduplicated logged GPU jobs and 96 wheel hashes; no GPU rerun.")


if __name__ == "__main__":
    main()
