"""Read-only progress and score summary. Runs on a login node without CUDA or PyTorch."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean, median, stdev


def read(path):
    return json.loads(path.read_text())


def progress(where, goal):
    history = where / "history.jsonl"
    if not history.is_file():
        return f"waiting for first epoch of {where.name}"
    rows = [json.loads(line) for line in history.read_text().splitlines() if line]
    step = rows[-1]["epoch"]
    rate = median(row["train_seconds"] for row in rows[-10:])
    suffix = f"best val {100*max(r['val'] for r in rows):.2f}% " if "val" in rows[-1] else ""
    remaining = max(0, goal-step) * rate / 3600
    return f"{where.name} {step}/{goal} {suffix}~{remaining:.2f} GPU h of SGD left in this stage"


def describe(values):
    return f"{mean(values):.2f}" + (f" +/- {stdev(values):.2f}" if len(values) > 1 else "")


def collect(root, protocol):
    groups = defaultdict(dict)
    for manifest in sorted(root.glob("*/manifest.json")):
        run = manifest.parent
        select = run / "selection"
        stage = run / protocol
        cfg = read(manifest)
        locked = select / "locked.json"
        if not locked.exists():
            print(run.name, progress(select, cfg["epochs"]))
            continue
        lock = read(locked)
        choice = lock["choice"]
        if not (stage / "report.json").is_file():
            status = progress(stage, lock["checkpoint"]["epoch"]) if protocol == "full" else "no holdout report"
            print(run.name, "locked", choice, status)
            continue
        report = read(stage / "report.json")
        decision = read(stage / "decision.json")
        if (decision["selection_sha256"] != hashlib.sha256(locked.read_bytes()).hexdigest()
                or report["choice"] != choice or choice != decision["choice"]
                or report["selected"] != report["test"][choice] or report["seed"] != cfg["seed"]
                or report["dataset"] != cfg["input"]["dataset"] or report["protocol"] != protocol):
            raise ValueError(f"Inconsistent selection or report for {run}")
        # Group only identical training and evaluation protocols on the same GPU model.
        hw = read(stage / "runtime.json")
        signature = {k: v for k, v in cfg.items() if k != "seed"}
        signature["runtime"] = hw
        key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:12]
        if cfg["seed"] in groups[key]:
            raise ValueError(f"Duplicate seed under {root}")
        groups[key][cfg["seed"]] = (run.name, report)
        print(f"{run.name} {choice} {report['selected']['correct']}/{report['selected']['n']} "
              f"{report['selected']['oa']:.2f}% | native {report['test']['native']['oa']:.2f}% | "
              f"historical gap {report['delta_historical_pp']:+.2f} pp | B1 {report['speedup_b1']:.2f}x")
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/recovery"))
    p.add_argument("--protocol", choices=["full", "holdout"], default="full")
    args = p.parse_args()
    if not any(args.root.glob("*/manifest.json")):
        p.error(f"No recovery runs under {args.root}")
    for key, seeds in collect(args.root, args.protocol).items():
        label = next(iter(seeds.values()))[0].rsplit("-s", 1)[0]
        rows = [r for _, r in seeds.values()]
        print(f"\n{label} {args.protocol}  seeds {sorted(seeds)}  config {key}")
        print("OA % by model (mean +/- sample SD for multiple seeds)")
        for name in ["selected", *rows[0]["test"]]:
            vals = [(r["selected"] if name == "selected" else r["test"][name])["oa"] for r in rows]
            print(f"{name:>14}  {describe(vals)}")
        print("Selected change vs native (pp)", describe([r["paired_vs_native"][r["choice"]]["pp"] for r in rows]))
        print("Selected B1 speedup vs native", describe([r["speedup_b1"] for r in rows]))
        print("Spatial correction used in", sum(r["spatial_active"] for r in rows), "of", len(rows), "seeds")


if __name__ == "__main__":
    main()
