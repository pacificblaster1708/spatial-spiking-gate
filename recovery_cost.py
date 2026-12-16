"""Inference cost accounting and interleaved end-to-end timing at a fixed precision."""
import random
import time

import numpy as np
import torch

from experiment import sync
from recovery_model import FIXED, predict, to_device


def macs(name, classes, params, points=1024, k=20, steps=4):
    """Per object, one dot-product term = one MAC. See RECOVERY.md for excluded work."""
    channels = [(3, 64), (64, 64), (64, 128), (128, 256)]
    edge = 2 * points * sum(i * o for i, o in channels)
    terms = dict(knn_dot_products=points**2 * sum(i for i, _ in channels),
                 graph_projections=edge * (k if name == "native" else 1),
                 point_projection=points * 512 * 1024,
                 classifier=steps * (2048 * 512 + 512 * 256 + 256 * classes),
                 spatial_products=0, correction=0)
    if params.get(name, {}).get("gain", 0.):
        if FIXED.get(name, name) in ("joint", "spatial_pool"):
            terms["spatial_products"] = (points + int(name == "spatial_pool")) * 27 * 512
        terms["correction"] = params[name]["weight"].numel()
    return {**terms, "total": sum(terms.values())}


def describe(ms, peak, batch):
    median = float(np.median(ms))
    return {"median_ms": median, "p95_ms": float(np.percentile(ms, 95)),
            "objects_s": 1e3 * batch / median, "samples_ms": ms,
            "peak_allocated_bytes": max(peak) if peak else None}


@torch.inference_mode()
def benchmark(net, x, params, choice, a):
    """Same GPU-resident examples, randomized method order and synchronized wall time."""
    names = list(dict.fromkeys(["native", "factor", "fast", "joint", "spatial_pool", *FIXED, choice]))
    weights = {key: to_device(p, a.device) for key, p in params.items() if key in names}
    samples = x.to(a.device)
    rng = random.Random(826)
    costs = {k: macs(k, a.classes, params, a.points) for k in ["native", "factor", "fast", *params]}
    result = dict(macs=costs, selected_mac_reduction_pct=100 * (
                  1 - costs[choice]["total"] / costs["native"]["total"]), timing={})
    for batch in dict.fromkeys((1, a.eval_batch)):
        if batch > len(samples):
            raise ValueError("Benchmark batch larger than validation set")
        times = {k: [] for k in names}
        peaks = {k: [] for k in names}
        for i in range(a.warmup + a.trials):
            ix = rng.randrange(len(samples) - batch + 1)
            pos = samples[ix:ix+batch]
            for key in rng.sample(names, len(names)):
                sync(a.device)
                if a.device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                z = predict(net, pos, key, weights.get(key))
                sync(a.device)
                elapsed = (time.perf_counter() - start) * 1000
                if i >= a.warmup:
                    times[key].append(elapsed)
                    if a.device == "cuda":
                        peaks[key].append(torch.cuda.max_memory_allocated())
                del z
        stats = {k: describe(times[k], peaks[k], batch) for k in names}
        speedup = stats["native"]["median_ms"] / stats[choice]["median_ms"]
        result["timing"][str(batch)] = dict(methods=stats, selected_speedup_vs_native=speedup,
            selected_speedup_vs_factor=stats["factor"]["median_ms"]/stats[choice]["median_ms"])
        print(f"B={batch} median ms", {k: round(v["median_ms"], 3) for k, v in stats.items()},
              f"selected/native speedup {speedup:.3f}x", flush=True)
    return result
