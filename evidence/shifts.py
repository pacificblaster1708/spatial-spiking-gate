"""Six fixed-size point-cloud shifts. Severity shares a random draw within each object."""
import numpy as np

SCHEDULE = {
    "jitter": (.005, .01, .02, .04, .08),
    "outliers": (.01, .03, .05, .10, .20),
    "missing_uniform": (.05, .10, .20, .30, .40),
    "occlusion": (.05, .10, .20, .30, .40),
    "rotation": (5, 10, 20, 40, 60),
    "stretch": (.04, .08, .16, .24, .32),
}
EXTRA = ("order", "jitter_then_occlusion", "occlusion_then_jitter")
NAMES = tuple(SCHEDULE) + EXTRA
CELLS = [(k, s) for k in SCHEDULE for s in range(1, 6)] + [
    ("order", 0), ("jitter_then_occlusion", 3), ("occlusion_then_jitter", 3)]


def shift_one(points, idx, family, severity, seed=314159):
    x = np.asarray(points, dtype=np.float32)
    n = len(x)
    if family not in NAMES or n < 2 or x.shape != (n, 3):
        raise ValueError("Expected a shift and N by 3 array")
    if ("_then_" in family and severity != 3) or (family == "order" and severity != 0):
        raise ValueError("Invalid control setting")
    if family in SCHEDULE and severity not in range(1, 6):
        raise ValueError("Severity must be 1 through 5")
    rng = np.random.default_rng([seed, NAMES.index(family), int(idx)])
    if family == "order":
        return x[rng.permutation(n)]
    if "_then_" in family:
        a, b = family.split("_then_")
        return shift_one(shift_one(x, idx, a, severity, seed), idx, b, severity, seed)
    p = SCHEDULE[family][severity-1]
    centre = x.mean(0)
    xc = x - centre
    radius = np.linalg.norm(xc, axis=1).max()
    if family == "jitter":
        out = x + p * radius * rng.standard_normal(x.shape)
    elif family == "rotation":
        axis = rng.standard_normal(3)
        u = axis / np.linalg.norm(axis)
        angle = np.deg2rad(p)
        out = (centre + np.cos(angle)*xc + np.sin(angle)*np.cross(u, xc)
               + (1.-np.cos(angle))*(xc @ u)[:, None]*u)
    elif family == "stretch":
        out = centre + xc * rng.permutation([1+p, 1/(1+p), 1.])
    else:
        count = min(n-1, max(1, round(n*p)))
        out = x.copy()
        order = rng.permutation(n)
        if family == "outliers":
            out[order[:count]] = centre + radius * rng.uniform(-1, 1, (count, 3))
        else:
            if family == "occlusion":
                ds = ((x-x[order[0]])**2).sum(1)
                order = np.argsort(ds, kind="stable")
            out[order[:count]] = x[rng.choice(order[count:], count, replace=True)]
    return np.asarray(out, dtype=np.float32)


def corrupt(x, ids, family, severity):
    return np.stack([shift_one(cloud, int(i), family, severity) for i, cloud in zip(ids, x)])
