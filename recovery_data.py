"""Original XYZ input convention for the accuracy-first classification runs."""
from pathlib import Path
import hashlib
import os
import tempfile

import numpy as np
import torch

from benchmark_data import SCANS, check, fingerprint, prepare
from recovery_scan import scan_sources
from data import load, partitions

SPLIT_SEED = 112
ORDER_SEED = 9137
POINTS = 1024
COUNTS = {"objbg": (2309, 581), "objonly": (2309, 581), "pb": (11416, 2882),
          "m10": (3991, 908), "m40": (9843, 2468)}
CLASSES = {k: {"m10": 10, "m40": 40}.get(k, 15) for k in COUNTS}


def digest(x):
    a = np.ascontiguousarray(x)
    return hashlib.sha256(memoryview(a).cast("B")).hexdigest()


@torch.no_grad()
def fps_indices(x, count, device, chunk=256):
    """Greedy batched Euclidean FPS, first index 0, ties use the lowest unused index."""
    if x.ndim != 3 or x.size(-1) != 3 or not 0 < count <= x.size(1):
        raise ValueError("Expected B x N x 3 and 0 < count <= N")
    indices = []
    for batch in x.split(chunk):
        coords = batch.to(device).transpose(1, 2).contiguous().unbind(1)
        n, points = batch.shape[:2]
        picked = torch.empty((n, count), dtype=torch.long, device=device)
        nearest = torch.full((n, points), torch.inf, device=device, dtype=x.dtype)
        farthest = torch.zeros((n, 1), dtype=torch.long, device=device)
        for j in range(count):
            picked[:, j:j+1] = farthest
            if j + 1 == count:
                break
            u, v, w = (c - c.gather(1, farthest) for c in coords)
            dist = u.square().add_(v.square()).add_(w.square())
            torch.minimum(dist, nearest, out=nearest)
            nearest.scatter_(1, farthest, -1.)
            farthest = nearest.argmax(1, keepdim=True)
        indices.append(picked.cpu())
    return torch.cat(indices)


def cached_fps(raw, path, count, device):
    """Key by raw XYZ, algorithm version and count. Never modify the old NPZ files."""
    if path.is_file():
        idx = torch.from_numpy(np.load(path, allow_pickle=False)).long()
        if (idx.shape != (len(raw), count) or int(idx.min()) < 0 or int(idx.max()) >= raw.size(1)
                or (idx[:, 0] != 0).any() or (idx.sort(1).values.diff(dim=1) == 0).any()):
            raise ValueError(f"Invalid FPS cache {path}. Move it aside to rebuild.")
        return idx
    print(f"Computing FPS for {len(raw)} scans on {device} ...", flush=True)
    idx = fps_indices(raw, count, device)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as f:
        np.save(f, idx.numpy().astype(np.int32), allow_pickle=False)
    os.replace(f.name, path)
    return idx


def from_h5(path, sampling, cache, device, count=POINTS):
    import h5py
    with h5py.File(path, "r") as h:
        xyz = np.asarray(h["data"], dtype=np.float32)
        labels = np.asarray(h["label"]).reshape(-1)
    if (xyz.ndim != 3 or xyz.shape[2] != 3 or xyz.shape[1] < count or
            len(labels) != len(xyz) or not np.isfinite(xyz).all() or
            not np.isfinite(labels).all() or not np.equal(labels, labels.astype(np.int64)).all()):
        raise ValueError(f"Bad XYZ or labels in {path}")
    raw = torch.from_numpy(xyz)
    info = {"raw_xyz_sha256": digest(xyz), "shape": list(xyz.shape),
            "labels_sha256": digest(labels), "file": path.name}
    if sampling == "fps":
        dst = cache / f"fps-v1-{count}-{info['raw_xyz_sha256']}.npy"
        idx = cached_fps(raw, dst, count, device)
        info["indices_sha256"] = digest(idx.numpy())
        x = raw.gather(1, idx[..., None].expand(-1, -1, 3))
    elif sampling in ("first", "legacy"):
        x = raw[:, :count].contiguous()
        if sampling == "legacy":
            # Exactly the NumPy operations from prepare.py, only for the ablation.
            a = x.numpy()
            a -= a.mean(1, keepdims=True)
            a /= np.linalg.norm(a, axis=-1).max(1)[:, None, None].clip(min=1e-8)
    else:
        raise ValueError(sampling)
    return x, torch.from_numpy(labels.astype(np.int64)), info


def fixed_order(x):
    rng = torch.Generator().manual_seed(ORDER_SEED)
    order = torch.rand(x.shape[:2], generator=rng).argsort(1)
    return x.gather(1, order[..., None].expand_as(x))


def prepare_data(data, key, device, sampling=None, order="shuffled", download=False, archive=None):
    data = Path(data)
    classes = CLASSES[key]
    info = {"dataset": key, "classes": classes, "points": POINTS, "order": order,
            "split_seed": SPLIT_SEED, "order_seed": ORDER_SEED if order == "shuffled" else None}
    legacy = data / f"{key}.npz"
    if key in SCANS and sampling == "legacy" and legacy.is_file():
        check(data, [key])
        x, y, test = load(legacy, classes, POINTS)
        info.update(sampling="legacy", normalized=True, npz_sha256=fingerprint(legacy))
    elif key in SCANS:
        sampling = sampling or "fps"
        paths = scan_sources(data, key, download, archive)
        rows = [from_h5(p, sampling, data / "ssg_fps", device) for p in paths]
        sizes = tuple(len(r[0]) for r in rows)
        if sizes != COUNTS[key] or any(r[2]["shape"][1] != 2048 for r in rows):
            raise ValueError(f"Expected {COUNTS[key]} scans with 2048 points each. Found {sizes}.")
        x, y = (torch.cat([r[i] for r in rows]) for i in (0, 1))
        test = torch.arange(len(y)) >= sizes[0]
        info.update(sampling=sampling, normalized=sampling == "legacy",
                    sources=[r[2] for r in rows])
        del rows
    else:
        if sampling or archive:
            raise ValueError("--sampling and --scan-zip apply only to ScanObjectNN")
        path = data / f"{key}.npz"
        if not path.is_file() and download:
            prepare(data, [key])
        check(data, [key])
        x, y, test = load(path, classes, POINTS)
        info.update(sampling="first", normalized=True, npz_sha256=fingerprint(path))
    if (int((~test).sum()), int(test.sum())) != COUNTS[key]:
        raise ValueError(f"Incorrect official split sizes for {key}")
    if not all(set(y[mask].tolist()) == set(range(classes)) for mask in (test, ~test)):
        raise ValueError(f"Unexpected classes or split for {key}")
    if order == "shuffled":
        # One fixed permutation per object. Training shuffles again every visit.
        x = fixed_order(x)
    elif order != "stored":
        raise ValueError(order)
    t, v, e = partitions(y, test, SPLIT_SEED)
    info.update(split_sizes=[len(t), len(v), len(e)], xyz_sha256=digest(x.numpy()),
                y_sha256=digest(y.numpy()), split_sha256=digest(torch.cat([t, v, e]).numpy()))
    print(f"{key} {info['sampling']} order={order} train/validation/test={info['split_sizes']}", flush=True)
    return (x, y, t, v, e), info
