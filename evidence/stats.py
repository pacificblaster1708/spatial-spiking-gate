"""Object-level inference. Never count the same object in different seeds as independent."""
import csv
import json
import math
import os
from pathlib import Path

import numpy as np


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def save_npz(path, **data):
    tmp = path.with_suffix(".npz.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **data)
    os.replace(tmp, path)


def metrics(z, y):
    """Calibration of raw softmax scores. NLL in nats, Brier summed over classes."""
    y = np.asarray(y, dtype=np.int64)
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] != len(y) or not len(y) or not np.isfinite(z).all():
        raise ValueError("Invalid predictions")
    if y.min() < 0 or y.max() >= z.shape[1]:
        raise ValueError("Invalid class ID")
    pred = z.argmax(1)
    ok = pred == y
    l = z - z.max(1, keepdims=True)
    lp = l - np.log(np.exp(l).sum(1, keepdims=True))
    prob = np.exp(lp)
    iy = (np.arange(len(y)), y)
    conf = prob.max(1)
    group = np.minimum(14, (conf * 15).astype(np.int64))
    ece = np.abs(np.bincount(group, weights=ok.astype(float) - conf)).sum() / len(y)
    return dict(n=len(y), correct=int(ok.sum()), oa=100 * ok.mean(),
                macro=100 * np.mean([ok[y == c].mean() for c in np.unique(y)]),
                nll=-lp[iy].mean(), brier=(np.square(prob).sum(1) - 2 * prob[iy] + 1).mean(),
                ece15=100 * ece)


def summarize(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean()), (float(x.std(ddof=1)) if x.size > 1 else None)


def bootstrap_rows(delta, draws=10000, seed=43):
    """Resample rows of a seeds x objects matrix jointly across fits."""
    delta = np.asarray(delta, dtype=float)
    if delta.ndim != 2 or not np.isfinite(delta).all() or 0 in delta.shape or draws < 1:
        raise ValueError("Expected finite seed-by-object matrix")
    # The empirical distribution of the seed average is discrete. A multinomial
    # draw over its support is exactly the ordinary paired object bootstrap.
    values, count = np.unique(delta.mean(0), return_counts=True)
    rng = np.random.default_rng(seed)
    n = int(count.sum())
    sims = np.concatenate([rng.multinomial(n, count / n, min(256, draws - i)) @ values / n
                           for i in range(0, draws, 256)])
    return tuple(float(x) for x in 100 * np.quantile(sims, [.025, .975]))


def mcnemar(fixed, harmed):
    """Two-sided exact binomial test on discordances within a single run."""
    n = int(fixed + harmed)
    if not n:
        return 1.
    k = np.arange(min(fixed, harmed) + 1)
    lg = np.array([math.lgamma(n+1) - math.lgamma(i+1) - math.lgamma(n-i+1)
                   - n*math.log(2) for i in k])
    return min(1., 2. * np.exp(lg).sum().item())


def paired_rows(ref, candidate, y):
    """Accept predictions shaped seeds by objects and one vector of labels."""
    a = np.atleast_2d(ref)
    b = np.atleast_2d(candidate)
    if a.shape != b.shape or a.shape[1] != len(y):
        raise ValueError("Prediction and label rows do not match")
    d = (b == y).astype(float) - (a == y)
    lo, hi = bootstrap_rows(d)
    fixed, harmed = int((d > 0).sum()), int((d < 0).sum())
    delta, sd = summarize(100 * d.mean(1))
    return dict(seeds=len(d), test_rows=len(y), delta_pp=delta, sd_pp=sd,
                lo=lo, hi=hi, fixed=fixed, harmed=harmed, changed=int((a != b).sum()),
                positive_seeds=int((d.sum(1) > 0).sum()),
                mcnemar_p=mcnemar(fixed, harmed) if len(d) == 1 else None)


def class_rows(ref, candidate, y):
    a, b = np.atleast_2d(ref), np.atleast_2d(candidate)
    change = (b == y).astype(float) - (a == y)
    for c in np.unique(y):
        mask = y == c
        sub = change[:, mask]
        yield dict(class_id=int(c), n=int(mask.sum()), fixed=int((sub > 0).sum()),
                   harmed=int((sub < 0).sum()), gain_pp=100*sub.mean(),
                   leave_out_pp=100*change[:, ~mask].mean() if not mask.all() else None)
