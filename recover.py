"""Accuracy-first SSG classification on the original four-step training path."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import tarfile

import numpy as np
import torch

from backbone import build
from benchmark_data import fingerprint
from experiment import read, recipe, save
from recovery_cost import benchmark
from recovery_data import CLASSES, POINTS, prepare_data
from recovery_eval import calibrate, recalibrate, test_once
from recovery_model import load_bundle, predict, to_device
from recovery_train import full_fit, preflight, select_checkpoint


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--dataset", choices=CLASSES, default="objbg")
    p.add_argument("--data", type=Path, default=Path("data7"))
    p.add_argument("--out", type=Path, default=Path("runs/recovery"))
    p.add_argument("--download", action="store_true", help="Fetch missing official input archives")
    p.add_argument("--scan-zip", type=Path, help="Alternative local h5_files.zip")
    p.add_argument("--sampling", choices=["fps", "first", "legacy"],
                   help="ScanObjectNN only. Default FPS. Legacy also normalizes the first points")
    p.add_argument("--order", choices=["shuffled", "stored"], default="shuffled")
    p.add_argument("--training", choices=["native", "matched"], default="native",
                   help="Original recurrence by default. Matched is a gradient ablation")
    p.add_argument("--protocol", choices=["full", "holdout"], default="full",
                   help="Full refits from scratch after validation. Holdout uses one fit")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--eval-batch", type=int, default=8)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--trials", type=int, default=50)
    p.add_argument("--threads", type=int, default=4)
    stage = p.add_mutually_exclusive_group()
    stage.add_argument("--check-only", action="store_true", help="Only verify the data and one update")
    stage.add_argument("--validation-only", action="store_true", help="Stop after locking on validation")
    a = p.parse_args(argv)
    if min(a.epochs, a.threads, a.trials, a.eval_batch) < 1 or a.batch < 2 or a.warmup < 0:
        p.error("Expected positive settings, training batch >= 2 and nonnegative warmup")
    a.classes = CLASSES[a.dataset]
    a.points = POINTS
    return a


def environment(a):
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No CUDA device visible. Run inside the H100 allocation with the GPU environment active.")
    torch.set_num_threads(a.threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    system = dict(python=sys.version.split()[0], torch=str(torch.__version__), numpy=np.__version__,
                  cuda=torch.version.cuda, device=a.device, threads=a.threads)
    if a.device == "cuda":
        gpu = torch.cuda.get_device_properties(0)
        system.update(gpu=gpu.name, memory_bytes=gpu.total_memory, cudnn=torch.backends.cudnn.version())
    print("Runtime", system, flush=True)
    return system


def code_hashes():
    src = Path(__file__).resolve().parent
    paths = [src / name for name in (
        "recover.py", "benchmark_data.py", "backbone.py", "data.py", "experiment.py",
        "residual.py", "evaluate.py", "historical.csv", "prepare.py")]
    paths += list(src.glob("recovery_*.py")) + list((src / "models").glob("*.py"))
    return {f.relative_to(src).as_posix(): fingerprint(f) for f in sorted(paths)}


def config(a, c, info):
    return dict(input=info, recipe=c, device=a.device, training=a.training, seed=a.seed, epochs=a.epochs,
                eval_batch=a.eval_batch, optimizer="SGD", lr=.1, momentum=.9, weight_decay=1e-5,
                schedule="cosine", eta_min=.001, smoothing=.2, dropout=.5, precision="fp32",
                source=code_hashes())


@contextmanager
def exclusive(path):
    """Avoid simultaneous writers on a shared Slurm checkout. Locks release on process exit."""
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as e:
                raise RuntimeError(f"Already running in {path.parent}") from e
        yield


def json_file(path):
    return json.loads(path.read_text())


def archive(root, dest):
    files = ["manifest.json", "splits.npz", "preflight.json", "selection/history.jsonl",
             "selection/locked.json", "selection/validation.npz"]
    result = ["report.json", "scores.npz", "cost.json", "runtime.json", "decision.json"]
    if dest.name == "full":
        result.append("history.jsonl")
    files.extend(f"{dest.name}/{file}" for file in result)
    tmp = dest / "details.tmp"
    with tarfile.open(tmp, "w:gz") as tar:
        for file in files:
            tar.add(root / file, arcname=f"{root.name}/{file}", recursive=False)
    os.replace(tmp, dest / "details.tgz")


def summary(report, dest):
    name = report["choice"]
    delta = report["paired_vs_native"][name]
    print(f"\n{report['dataset']} seed {report['seed']} {report['protocol']} | choice locked on validation: {name}")
    for key, row in report["test"].items():
        print(f"{key:>13}: {row['correct']}/{row['n']}  OA {row['oa']:.2f}%  macro {row['macro']:.2f}%")
    print("Spatial correction active in selected model:", report["spatial_active"])
    print(f"Selected vs native {delta['pp']:+.2f} pp, fixed {delta['fixed']}, harmed {delta['harmed']}.")
    print(f"Against historical {report['historical_oa_pct']:.2f}%: {report['delta_historical_pp']:+.2f} pp."
          f" Need {report['correct_to_exceed_historical']} correct to exceed it.")
    print(f"Counted MAC reduction {report['selected_mac_reduction_pct']:.2f}%, "
          f"B=1 measured speedup vs native {report['speedup_b1']:.3f}x")
    print("Deploy", dest / "bundle.pt", "\nShare", dest / "details.tgz", flush=True)


def run(root, data, info, a, runtime):
    c = recipe(a.training, a)
    meta = config(a, c, info)
    x, y, t, v, e = data
    mf = root / "manifest.json"
    if mf.exists() and json_file(mf) != meta:
        raise ValueError("The code, inputs or training settings changed. Use a fresh --out.")
    if not mf.exists():
        save(mf, meta)
    if not (root / "splits.npz").exists():
        with (root / "splits.tmp").open("wb") as f:
            np.savez(f, train=t.numpy(), val=v.numpy(), test=e.numpy())
        os.replace(root / "splits.tmp", root / "splits.npz")
    if a.check_only or not (root / "preflight.json").exists():
        check = preflight(c, data, a)
        if not (root / "preflight.json").exists():
            save(root / "preflight.json", {"runtime": runtime, **check})
        if a.check_only:
            return
    stage = root / "selection"
    dest = root / a.protocol
    dest.mkdir(exist_ok=True)
    if (dest / "report.json").is_file() and not a.validation_only:
        report = json_file(dest / "report.json")
        if not (dest / "details.tgz").is_file():
            archive(root, dest)
        summary(report, dest)
        return
    if (stage / "locked.json").is_file():
        lock = json_file(stage / "locked.json")
        print("Reusing locked validation choice", lock["choice"], flush=True)
        if a.protocol == "holdout" and not a.validation_only:
            net = build(a.classes, weights=stage / "best.pt").to(a.device).eval()
            params = read(stage / "params.pt")
    else:
        net, best = select_checkpoint(stage, c, meta, data, a)
        lock, params = calibrate(net, x[t], y[t], x[v], y[v], v, a, stage, best)
    if a.validation_only:
        print("Stopped before any test prediction.", stage / "locked.json", flush=True)
        return
    choice = lock["choice"]
    stop = lock["checkpoint"]["epoch"]
    full_stats = None
    if a.protocol == "full":
        # Reinitialize on the original training split. The test indices are never fitted.
        train_ids = torch.cat([t, v]).sort().values
        net, full_stats = full_fit(dest, c, meta, x, y, train_ids, a, stop)
        if (dest / "params.pt").is_file():
            params = read(dest / "params.pt")
        else:
            params = recalibrate(net, x[train_ids], y[train_ids], a, lock)
            save(dest / "params.pt", params)
    save(dest / "runtime.json", dict(**runtime, warmup=a.warmup, trials=a.trials))
    save(dest / "decision.json", dict(choice=choice, stop_epoch=stop, protocol=a.protocol,
         selection_sha256=fingerprint(stage / "locked.json"), settings=lock["settings"]))
    save(dest / "bundle.pt", {"format": "ssg-recovery-v1", "input": info, "choice": choice,
         "params": params.get(choice, {}), "model_state_dict": net.state_dict()})
    # Check a round trip before proceeding. This also verifies skipped corrections.
    classifier, _, _ = load_bundle(dest / "bundle.pt", a.device)
    probe = x[v[:a.eval_batch]].to(a.device)
    expected = predict(net, probe, choice, to_device(params.get(choice, {}), a.device))
    torch.testing.assert_close(classifier(probe), expected, rtol=1e-5, atol=1e-6)
    del classifier
    cost = benchmark(net, x[v], params, choice, a)
    save(dest / "cost.json", cost)
    result = test_once(net, x[e], y[e], e, a, dest, params, choice)
    report = dict(dataset=a.dataset, training=a.training, seed=a.seed, protocol=a.protocol, choice=choice,
                  settings=lock["settings"], spatial_active=choice in ("joint", "spatial_pool") and
                  bool(params[choice]["gain"]),
                  selection=lock["checkpoint"], full_fit=full_stats, **result,
                  selected_mac_reduction_pct=cost["selected_mac_reduction_pct"],
                  speedup_b1=cost["timing"]["1"]["selected_speedup_vs_native"])
    save(dest / "report.json", report)
    archive(root, dest)
    summary(report, dest)


def main(argv=None):
    a = arguments(argv)
    runtime = environment(a)
    data, info = prepare_data(a.data, a.dataset, a.device, a.sampling, a.order, a.download, a.scan_zip)
    root = a.out / f"{a.dataset}-{a.training}-{info['sampling']}-{a.order}-s{a.seed}"
    root.mkdir(exist_ok=True, parents=True)
    print("Run directory", root, flush=True)
    with exclusive(root / ".running"):
        run(root, data, info, a, runtime)


if __name__ == "__main__":
    main()
