"""Conditional permutation penalties for position-by-channel readouts.

All factor estimates use fitting rows only. For each channel the penalty is the
expected squared score fluctuation under a uniform reassignment of its values
within the object. Cross-channel terms are intentionally not included.
"""
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np

from backbone import cutoff, edge_values, forward
from experiment import save, read
from recovery_eval import finite, fixed_fit, save_scores
from recovery_model import FIXED_GAIN, FIXED_LAM, fast_head, to_device
from residual import apply, balanced_logits
from .stats import metrics, load_json

GAMMAS = (0., .25, 1., 4.)
GAINS = (0., .25, .5, 1., 2., 4.)
CHANNELS = (64, 64, 128, 256)
SHUFFLES = (271, 577, 811)
BUDGETS = (5, 10, 20, 35, 50, 80)


def normalize(x):
    x = x - x.mean(1, keepdim=True)
    return x / x.norm(dim=2, keepdim=True).amax(1, keepdim=True).clamp_min(1.e-6)


def lattice(u, width=3):
    knots = torch.linspace(-1, 1, width, dtype=u.dtype, device=u.device)
    a, b, c = (1 - (u.unsqueeze(-1) - knots).abs() * ((width-1)/2)).clamp_min(0).unbind(2)
    return (a[..., None, None] * b[..., None, :, None] * c[..., None, None, :]).flatten(2)


def joint(phi, h):
    return torch.bmm(phi.transpose(1, 2), h) / h.size(1)


def moments(phi, h):
    """Per-object covariance of position features and channel variance / (N - 1)."""
    if h.size(1) < 2:
        raise ValueError("A permutation comparison requires at least two points")
    centered = phi - phi.mean(1, keepdim=True)
    return joint(centered, centered), h.var(1, unbiased=False) / (h.size(1) - 1)


def accumulate(G, R):
    # Sum the analytic permutation covariances without enumerating N! assignments.
    return (R.double().T @ G.double().flatten(1)).view(R.size(1), G.size(1), G.size(2))


def penalty(blocks):
    blocks = .5 * (blocks + blocks.transpose(1, 2))
    scale = blocks.diagonal(dim1=-2, dim2=-1).mean()
    return blocks / scale.clamp_min(1.e-15)


def reshape_features(x, dims):
    return x.view(len(x), dims, -1).permute(2, 1, 0).contiguous()


def unshape_features(x):
    return x.permute(2, 1, 0).flatten(1)


def penalized_fit(h, z, y, P, gamma, lam=FIXED_LAM):
    """Minimize squared loss with channel-block ridge, folding factors into W.

    h = [samples, knots * channels] in knot-major order. The train-only RMS
    divisor is computed BEFORE whitening, so gamma=0 is ordinary ridge.
    """
    if gamma < 0 or lam <= 0:
        raise ValueError("Invalid ridge penalty")
    if not gamma:
        return fixed_fit(h, z, y, 1., lam)
    mu = h.mean(0)
    centered = h - mu
    rms = centered.square().sum(1).mean().sqrt().clamp_min(1.e-6)
    L = torch.linalg.cholesky(torch.eye(P.shape[-1], dtype=P.dtype, device=P.device) + gamma * P)
    b = reshape_features((centered / rms).double(), P.size(-1))
    X = unshape_features(torch.linalg.solve_triangular(L, b, upper=False))
    del b
    target = F.one_hot(y, z.size(1)).float()
    target = (target-target.mean(0)).double()
    dual = X.size(0) < X.size(1)
    gram = X @ X.T if dual else X.T @ X
    gram.diagonal().add_(lam)
    v = X.T @ torch.linalg.solve(gram, target) if dual else torch.linalg.solve(gram, X.T @ target)
    folded = torch.linalg.solve_triangular(L.transpose(1, 2), reshape_features(v.T, P.size(-1)), upper=True)
    w = unshape_features(folded).T.contiguous().float() / rms
    bias = -(mu @ w)
    scale = (balanced_logits(z).square().mean().sqrt().clamp_min(1e-6)
             / balanced_logits(h @ w + bias).square().mean().sqrt().clamp_min(1e-6))
    return dict(weight=finite(w*scale), bias=finite(bias*scale), gain=1., lam=lam)


def shuffled(h, ids, stream):
    """One complete row permutation per object. Same mapping across model seeds."""
    idx = np.stack([np.random.default_rng([stream, int(i)]).permutation(h.size(1)) for i in ids])
    return h.gather(1, torch.as_tensor(idx, device=h.device).unsqueeze(2).expand_as(h))


def graph(net, pos, analog):
    if not analog:
        return forward(net, pos, return_graph=True), None
    # Same graph implementation, also retaining the currents before firing.
    bits, analogs = [], []
    x = pos
    m = net.model
    for layer in range(1, 5):
        idx = m.knn(x.transpose(1, 2), m.k)
        p, q = edge_values(x, idx, getattr(m, "conv" + str(layer)), False)
        u = p.max(2).values + q
        x = (u > cutoff(net.step)).to(pos.dtype)
        bits.append(x)
        analogs.append(u)
    return torch.cat(bits, 2), torch.cat(analogs, 2)


def describe(pos, h, ids, analog=None):
    u = normalize(pos)
    phi = lattice(u)
    S = joint(phi, h)
    G, R = moments(phi, h)
    product = phi.mean(1).unsqueeze(2) * h.mean(1).unsqueeze(1)
    arrays = dict(joint=S.flatten(1), independent=product.flatten(1),
                  covariance=(S-product).flatten(1))
    for s in SHUFFLES:
        arrays["shuffle_"+str(s)] = joint(phi, shuffled(h, ids, s)).flatten(1)
    arrays["linear"] = joint(u, h).flatten(1)
    if analog is not None:
        arrays["current"] = joint(phi, analog).flatten(1)
        for width in (2, 4):
            arrays["grid_"+str(width)] = joint(lattice(u, width), h).flatten(1)
    return arrays, accumulate(G, R)


@torch.inference_mode()
def collect(net, x, idx, a, detail=False, simple=False):
    arrays, total = {}, None
    start = 0
    for ids in idx.split(a.eval_batch):
        pos = x[ids].to(a.device)
        h, currents = graph(net, pos, detail)
        if simple:
            phi = lattice(normalize(pos))
            batch = {"joint": joint(phi, h).flatten(1)}
            P = accumulate(*moments(phi, h))
        else:
            batch, P = describe(pos, h, ids.tolist(), currents)
        batch["fast"] = fast_head(net, h)[0]
        total = P if total is None else total + P
        for key, val in batch.items():
            if key not in arrays:
                arrays[key] = torch.empty(len(idx), val.size(1), dtype=val.dtype)
            arrays[key][start:start+len(ids)].copy_(val)
        start += len(ids)
    return arrays, penalty(total / len(idx))


@torch.inference_mode()
def lock_on_clean(net, x, y, tr, va, a, root):
    """Only tr and va index the shared arrays. Test IDs are never passed here."""
    if (root/"lock.json").is_file():
        return load_json(root/"lock.json")
    fit, P = collect(net, x, tr, a, simple=True)
    val, _ = collect(net, x, va, a, simple=True)
    X, z, target = fit["joint"].to(a.device), fit["fast"].to(a.device), y[tr].to(a.device)
    results = []
    for g in GAMMAS:
        w = penalized_fit(X, z, target, P, g)
        corr = val["joint"].to(a.device) @ w["weight"] + w["bias"]
        for gain in GAINS:
            logits = val["fast"] + gain*corr.cpu()
            hits = int((logits.argmax(1) == y[va]).sum())
            results.append(dict(gamma=g, gain=gain, hits=hits))
    def best(rows):
        return max(rows, key=lambda x:(x["hits"], -x["gamma"], -x["gain"]))
    gaps = val["fast"].topk(2,dim=1).values
    margins = (gaps[:,0]-gaps[:,1]).double().numpy()
    thresholds={str(q):float(np.quantile(margins, q/100)) for q in BUDGETS}
    lock = dict(margin_thresholds=thresholds,regularized=best(results), ordinary=best([r for r in results if not r["gamma"]]),
                grid=results, validation_n=len(va), penalty=FIXED_LAM)
    save(root/"lock.json", lock)
    return lock


def variants(features, detail):
    for key, value in features.items():
        if key != "fast":
            yield key, value
    if detail:
        h = features["joint"].view(len(features["joint"]), 27, sum(CHANNELS))
        layers = h.split(CHANNELS, dim=2)
        for i, value in enumerate(layers):
            yield f"only_L{i+1}", value.flatten(1)
            # Dropping a block and refitting gives the same predictions as zeroing it
            # before an isotropic ridge fit, without materializing a block of zeros.
            yield f"drop_L{i+1}", torch.cat(layers[:i]+layers[i+1:], dim=2).flatten(1)


@torch.inference_mode()
def study(selection, final, data, a, root, detail):
    x, y, tr, va, te = data
    lock = lock_on_clean(selection, x, y, tr, va, a, root)
    train = torch.cat((tr, va)).sort().values if a.protocol == "full" else tr
    fit, P = collect(final, x, train, a, detail)
    test, _ = collect(final, x, te, a, detail)
    z = fit["fast"].to(a.device)
    target = y[train].to(a.device)
    fast = test["fast"].to(a.device)
    outputs = {"fast": fast.cpu()}
    dims, models = {}, {}
    for (name, f), (other, t) in zip(variants(fit, detail), variants(test, detail), strict=True):
        if name != other:
            raise RuntimeError("Descriptor order changed")
        p = fixed_fit(f.to(a.device), z, target, FIXED_GAIN, FIXED_LAM)
        outputs[name] = finite(apply(fast, t.to(a.device), p)).cpu()
        dims[name] = f.size(1)
        if name == "joint":
            models["fixed"] = to_device(p, "cpu")
        print("Fitted", name, f.size(1), flush=True)
    # The penalty sweep has fixed gain. These extra arms cannot change the lock.
    for gamma in GAMMAS:
        p = penalized_fit(fit["joint"].to(a.device), z, target, P, gamma)
        for key in ("regularized", "ordinary"):
            setting = lock[key]
            if setting["gamma"] == gamma:
                arm = dict(p, gain=setting["gain"])
                outputs[key] = finite(apply(fast, test["joint"].to(a.device), arm)).cpu()
                models[key] = to_device(arm, "cpu")
        if gamma:
            arm = dict(p, gain=FIXED_GAIN)
            outputs["gamma_"+str(gamma)] = finite(apply(fast, test["joint"].to(a.device), arm)).cpu()
            if gamma == 1.:
                models["penalty_fixed"] = to_device(arm, "cpu")
    save(root/"maps.pt", models)
    save_scores(root/"scores.npz", te, y[te], outputs)
    result = dict(locked=lock, widths=dims, fixed_gain=FIXED_GAIN, fixed_ridge=FIXED_LAM,
                  scores={k:metrics(v.numpy(),y[te].numpy()) for k,v in outputs.items()})
    save(root/"report.json", result)
    return result
