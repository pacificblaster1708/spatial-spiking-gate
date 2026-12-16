"""Fit corrections without test labels. Compare locked predictors on the same objects."""
import csv
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from backbone import forward, readout
from evaluate import paired, score
from experiment import save
from recovery_model import (CHOICES, FIXED, FIXED_GAIN, FIXED_LAM, PARTS, balance_spatial,
                            fast_head, features, to_device)
from residual import apply, balanced_logits, fit


def save_scores(path, ids, y, logits):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, ids=ids.numpy(), labels=y.numpy(),
                            **{name: z.cpu().numpy() for name, z in logits.items()})
    os.replace(temp, path)


def finite(z):
    if not torch.isfinite(z).all():
        raise ArithmeticError("Nonfinite features, logits or coefficients")
    return z


@torch.inference_mode()
def extract(net, xyz, a, parts=PARTS, references=False):
    """Cache only the pooled descriptors on the host, never full point activations."""
    arrays, logits = {}, {"fast": []}
    if references:
        logits.update(native=[], factor=[])
    start = 0
    for batch in xyz.split(a.eval_batch):
        pos = batch.to(a.device)
        h = forward(net, pos, return_graph=True)
        z, pool = fast_head(net, h)
        logits["fast"].append(z.cpu())
        if references:
            logits["factor"].append(readout(net, [h]).cpu())
            logits["native"].append(net(pos)["x"].cpu())
        if parts:
            for name, val in features(pos, h, pool, parts).items():
                if name not in arrays:
                    arrays[name] = torch.empty((len(xyz), val.size(1)), dtype=val.dtype)
                arrays[name][start:start+len(pos)].copy_(val)
        start += len(pos)
    return {k: finite(torch.cat(v)) for k, v in logits.items()}, arrays


def fixed_fit(h, z, y, gain, lam):
    """Same ridge objective and training-only scaling as residual.fit, with a frozen grid point."""
    if gain == 0.:
        return dict(gain=gain, lam=lam)
    mu = h.mean(0)
    a = h - mu
    norm = a.square().sum(1).mean().sqrt().clamp_min(1e-6)
    a = (a / norm).double()
    rhs = F.one_hot(y, z.size(1)).float()
    rhs = (rhs - rhs.mean(0)).double()
    dual = a.size(0) < a.size(1)
    gram = a @ a.T if dual else a.T @ a
    gram.diagonal().add_(lam)
    w = (a.T @ torch.linalg.solve(gram, rhs) if dual else torch.linalg.solve(gram, a.T @ rhs))
    w = w.float() / norm
    bias = -(mu @ w)
    log_norm = balanced_logits(z).square().mean().sqrt().clamp_min(1e-6)
    scale = log_norm / balanced_logits(h @ w + bias).square().mean().sqrt().clamp_min(1e-6)
    return dict(weight=w * scale, bias=bias * scale, gain=gain, lam=lam)


def fold(name, params, scale):
    # Fuse the RMS balancing into the exported linear map, with no extra pass at test time.
    if params["gain"] == 0.:
        return dict(gain=0., lam=params["lam"])
    if name == "spatial_pool":
        params["weight"][2048:] *= scale
    finite(params["weight"])
    finite(params["bias"])
    return params


def corrected(base, h, p):
    return base if not p["gain"] else finite(apply(base, h, p))


def select(scores):
    # The original temporal readout on the factored graph is a numerical diagnostic only.
    return max(CHOICES, key=lambda name: scores[name]["correct"])


@torch.inference_mode()
def calibrate(net, train_x, train_y, val_x, val_y, val_ids, a, where, best):
    n = len(train_y)
    print(f"Extracting {n} training descriptors and {len(val_y)} validation rows", flush=True)
    tz, th = extract(net, train_x, a)
    vz, vh = extract(net, val_x, a, references=True)
    z = torch.cat([tz["fast"], vz["fast"]]).to(a.device)
    y = torch.cat([train_y, val_y]).to(a.device)
    tr = torch.arange(n, device=a.device)
    va = torch.arange(n, len(y), device=a.device)
    params, grid, settings = {}, {}, {}
    for name in PARTS:
        h = finite(torch.cat([th.pop(name), vh[name]]).to(a.device))
        h, scale = balance_spatial(h, n) if name == "spatial_pool" else (h, None)
        p, grid[name] = fit(h, z, y, tr, va)
        p = fold(name, p, scale)
        settings[name] = {"gain": p["gain"], "lam": p["lam"]}
        val_h = vh.pop(name).to(a.device)
        vz[name] = corrected(z[n:], val_h, p).cpu()
        for label, part in FIXED.items():
            if name == part:
                fixed = fixed_fit(h[:n], z[:n], y[:n], FIXED_GAIN, FIXED_LAM)
                settings[label] = {"gain": FIXED_GAIN, "lam": FIXED_LAM}
                vz[label] = corrected(z[n:], val_h, fixed).cpu()
                params[label] = to_device(fixed, "cpu")
        params[name] = to_device(p, "cpu")
        del h, p
    validation = {name: score(val, val_y) for name, val in vz.items()}
    choice = select(validation)
    lock = dict(choice=choice, tie_priority=list(CHOICES), checkpoint=best, validation=validation,
                settings=settings, grid=grid, grid_columns=["lambda", "gain", "validation_correct"])
    save_scores(where / "validation.npz", val_ids, val_y, vz)
    save(where / "params.pt", params)
    save(where / "locked.json", lock)
    print("Locked before test", choice, validation[choice], "native", validation["native"], flush=True)
    return lock, params


@torch.inference_mode()
def recalibrate(net, train_x, train_y, a, lock):
    """Fit once on all training rows. Test objects and labels are not arguments."""
    settings = lock["settings"]
    active = [p for p in PARTS if settings[p]["gain"] or p in FIXED.values()]
    params = {p: dict(settings[p]) for p in PARTS if p not in active}
    if active:
        logits, arrays = extract(net, train_x, a, active)
        z = logits["fast"].to(a.device)
        y = train_y.to(a.device)
        for name in active:
            h = finite(arrays.pop(name).to(a.device))
            h, scale = balance_spatial(h, len(h)) if name == "spatial_pool" else (h, None)
            for label, part in FIXED.items():
                if name == part:
                    params[label] = to_device(fixed_fit(h, z, y, **settings[label]), "cpu")
            p = fixed_fit(h, z, y, **settings[name])
            params[name] = to_device(fold(name, p, scale), "cpu")
            del h, p
    return params


def historical(key):
    with Path(__file__).with_name("historical.csv").open(newline="", encoding="utf-8") as f:
        return float(next(row for row in csv.DictReader(f) if row["id"] == "graph_t4")[key])


def difference(a, b):
    return dict(max_abs_logit_difference=float((a-b).abs().max()),
                changed_top1=int((a.argmax(1) != b.argmax(1)).sum()),
                objects_max_logit_diff_gt_1e_minus_6=int(((a-b).abs().amax(1) > 1e-6).sum()))


@torch.inference_mode()
def test_once(net, test_x, test_y, test_ids, a, root, params, choice):
    active = [p for p in PARTS if params[p]["gain"] or p in FIXED.values()]
    zs, hs = extract(net, test_x, a, active, references=True)
    # Match deployment batch sizes, including the final partial batch.
    for name in (*PARTS, *FIXED):
        if not params[name]["gain"]:
            zs[name] = zs["fast"]
            continue
        p = to_device(params[name], a.device)
        zs[name] = torch.cat([corrected(z.to(a.device), h.to(a.device), p).cpu() for z, h in
                              zip(zs["fast"].split(a.eval_batch), hs[FIXED.get(name, name)].split(a.eval_batch))])
    save_scores(root / "scores.npz", test_ids, test_y, zs)
    scores = {name: score(z, test_y) for name, z in zs.items()}
    for name, z in zs.items():
        # The supplied historical evaluator gave every batch equal weight.
        hits = (z.argmax(1) == test_y).double()
        scores[name]["legacy_mean_of_batch32_pct"] = 100 * float(
            torch.stack([s.mean() for s in hits.split(32)]).mean())
    target = historical(a.dataset)
    selected = scores[choice]
    comparison = {name: paired(zs["native"], z, test_y) for name, z in zs.items()}
    return dict(test=scores, selected=selected, paired_vs_native=comparison,
                paired_vs_fast={name: paired(zs["fast"], zs[name], test_y) for name in (*PARTS, *FIXED)},
                joint_fixed_vs_rate_fixed=paired(zs["rate_fixed"], zs["joint_fixed"], test_y),
                spatial_pool_vs_pool=paired(zs["pool"], zs["spatial_pool"], test_y),
                native_vs_factor=difference(zs["native"], zs["factor"]),
                factor_vs_fast=difference(zs["factor"], zs["fast"]),
                historical_oa_pct=target, delta_historical_pp=selected["oa"] - target,
                correct_to_exceed_historical=int(np.floor(len(test_y)*target/100))+1)
