"""Label-free top-1 routing and separate, descriptive cross-fitted calibration checks.

Final classification scores never use these routines. For real deployment fit
the cutoff on fresh, exchangeable inputs AFTER freezing all models. The historic
analysis instead uses two-way cross-fitting within the saved evaluation rows.
"""
import numpy as np

from .stats import metrics

SPLIT = 2719
REPEATS = 50


def gaps(z):
    z = np.asarray(z, dtype=np.float64)
    if z.ndim < 2 or z.shape[-1] < 2 or not np.isfinite(z).all():
        raise ValueError("Expected finite logits with at least two classes")
    t = np.partition(z, -2, axis=-1)[..., -2:]
    return t.max(-1) - t.min(-1)


def disagreements(base, full):
    """Inputs are (models, independent objects, classes) or a single model's 2D scores."""
    a, b = np.asarray(base), np.asarray(full)
    if a.shape != b.shape or a.ndim not in (2,3) or not np.isfinite(b).all():
        raise ValueError("Logit shape mismatch or invalid scores")
    m = np.atleast_2d(gaps(a))
    flip = np.atleast_2d(a.argmax(-1) != b.argmax(-1))
    return np.where(flip, m, 0.).max(0)


def threshold(calibration_base, calibration_full, alpha=None):
    """One common margin threshold protects any model on a NEW unit, marginally.

    alpha=None takes the maximum score, with bound 1/(n+1). An order statistic
    above the last observed position requires evaluating all rows. A tie is
    always routed. Selection data or a test-time shift can invalidate the bound.
    """
    score = disagreements(calibration_base, calibration_full)
    n = len(score)
    if not n or (alpha is not None and not 0 < alpha < 1):
        raise ValueError("Provide a nonempty calibration set and 0 < alpha < 1")
    k = n if alpha is None else int(np.ceil((n+1)*(1-alpha)))
    return float(np.partition(score, k-1)[k-1]) if k <= n else float("inf")


def folds(n, key=SPLIT):
    if n < 2:
        raise ValueError("Need at least two independent evaluation units")
    a, b = np.array_split(np.random.default_rng(key).permutation(n), 2)
    return ((a,b), (b,a))


def inverse_temp(z, y):
    """Minimize held-in NLL on [1/64, 64] by bisection of its monotone derivative."""
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(1,keepdims=True)
    observed = z[np.arange(len(y)),y].sum()
    lo, hi = 1/64, 64.
    for _ in range(44):
        mid = (lo+hi)/2
        p = np.exp(mid*z)
        grad = ((p*z).sum(1)/p.sum(1)).sum()-observed
        if grad > 0:
            hi = mid
        else:
            lo = mid
    return (hi+lo)/2


def temperature_audit(z, y):
    """Independent of routing. Uses labels on the complementary fold only."""
    z = np.asarray(z, dtype=np.float64)
    scaled = np.empty_like(z)
    temp = []
    for train, test in folds(len(y)):
        beta = inverse_temp(z[train], y[train])
        temp.append(1/beta)
        scaled[test] = beta*z[test]
    if not np.array_equal(z.argmax(1), scaled.argmax(1)):
        raise ArithmeticError("Positive scaling changed a rank")
    return dict(T0=temp[0], T1=temp[1], **metrics(scaled,y))


def replay(base, full, labels, active, repeats=REPEATS):
    """Yield diagnostics separately by split. The first split is the reporting split.

    Pool the disagreement events by object ACROSS model seeds before taking
    the maximum. No label, score, or rank from the evaluation half sets its cutoff.
    """
    a,b = np.asarray(base,dtype=np.float64), np.asarray(full,dtype=np.float64)
    labels = np.asarray(labels)
    enabled = np.asarray(active,dtype=bool)
    if a.ndim != 3 or a.shape != b.shape or a.shape[:2] != (len(enabled),len(labels)):
        raise ValueError("Expected aligned models by objects by classes")
    if not np.array_equal(a[~enabled], b[~enabled]):
        raise ValueError("Disabled heads must be identities")
    margin = gaps(a)
    pred_a, pred_b = a.argmax(-1), b.argmax(-1)
    changed = pred_a != pred_b
    diff = (pred_b==labels).astype(int)-(pred_a==labels).astype(int)
    n = len(labels)
    score = disagreements(a,b)
    # Rank, confidence and entropy use only the uncorrected classifier.
    l = a-a.max(-1,keepdims=True)
    logprob = l-np.log(np.exp(l).sum(-1,keepdims=True))
    cheap = dict(margin20=margin, confidence20=np.exp(logprob).max(-1),
                 entropy20=(np.exp(logprob)*logprob).sum(-1))
    for key in range(SPLIT, SPLIT+repeats):
        masks = {"max":np.zeros_like(changed)}
        if key==SPLIT:
            masks.update({k:np.zeros_like(changed) for k in cheap})
        cutoffs=[]
        for ca,te in folds(n,key):
            tau = score[ca].max()
            cutoffs.append(float(tau))
            masks["max"][:,te] = margin[:,te] <= tau
            if key==SPLIT:
                for name, x in cheap.items():
                    q = np.quantile(x[:,ca],.2,axis=1,keepdims=True)
                    masks[name][:,te] = x[:,te] <= q
        for name, mask in masks.items():
            mask &= enabled[:,None]
            missed = ~mask & changed
            d = diff*mask
            yield dict(split=key,policy=name,rows=n,models=len(a),active=int(enabled.sum()),
                    opportunities=int(enabled.sum())*n,used=int(mask.sum()),
                    used_pct=100*mask.mean(),disagreements=int(missed.sum()),
                    objects_missed=int(missed.any(0).sum()),changed_full=int(changed.sum()),
                    repaired=int((d>0).sum()),harmed=int((d<0).sum()),net=int(d.sum()),
                    full_net=int(diff.sum()),vs_full_pp=100*float((d-diff).mean()),
                    random_expected_net=float((mask.mean(1)*diff.sum(1)).sum()),
                    tau0=cutoffs[0] if name=="max" else None,tau1=cutoffs[1] if name=="max" else None)


def skip_probabilities(margin, scores, n_cal):
    """Integrate the max-disagreement policy over ALL equal-size calibration sets.

    margin[j,i] is the base top-two gap for seed j on row i. scores[i] is the
    largest gap among switching seeds on i, or zero. The evaluation row cannot
    appear in its own calibration set. Ties always run the spatial computation.
    """
    m, s = np.asarray(margin, dtype=np.float64), np.asarray(scores, dtype=np.float64)
    if (s.ndim != 1 or m.shape[-1] != len(s) or not 0 < n_cal < len(s)
            or (m < 0).any() or (s < 0).any() or not np.isfinite(m).all() or not np.isfinite(s).all()):
        raise ValueError("Invalid margins or calibration sample size")
    n = len(s)
    # b other scores at least as large as the queried margin. Exclude self.
    b = n-np.searchsorted(np.sort(s), m, side="left")-(s>=m).astype(int)
    # p_b = comb(n-1-b,n_cal) / comb(n-1,n_cal); stable even for large n.
    j = np.arange(n-1)
    p = np.r_[1.,np.cumprod(np.maximum(0.,(n-1-j-n_cal)/(n-1-j)))]
    return np.where(m > 0,p[b],0.)


def exact(base, full, labels, active):
    """Expected workload and error for uniform held-out rows; no Monte Carlo."""
    a,b = np.asarray(base,dtype=np.float64), np.asarray(full,dtype=np.float64)
    enabled = np.asarray(active,dtype=bool)
    y = np.asarray(labels)
    if a.ndim != 3 or a.shape != b.shape or a.shape[:2] != (len(enabled),len(y)):
        raise ValueError("Expected aligned models by objects by classes")
    if not np.array_equal(a[~enabled],b[~enabled]):
        raise ValueError("Disabled heads must be identities")
    g = gaps(a)
    s = disagreements(a,b)
    pred_a, pred_b = a.argmax(-1), b.argmax(-1)
    delta = (pred_b==y).astype(int)-(pred_a==y).astype(int)
    n = len(y)
    for k in sorted({v for v in (32,64,128,256,n//2) if 0<v<n}):
        skip = skip_probabilities(g,s,k)
        use = enabled[:,None]*(1-skip)
        disagree = (pred_a!=pred_b)*skip
        # For each object, a disagreement in ANY seed occurs iff its score
        # strictly exceeds the maximum score in the calibration sample.
        obj = skip_probabilities(s,s,k)
        if obj.mean() > 1/(k+1)+1.e-12 or disagree.mean() > obj.mean()+1.e-12:
            raise ArithmeticError("Violation of the finite-population rank bound")
        yield dict(rows=n,models=len(a),active=int(enabled.sum()),calibration=k,half=int(k==n//2),
                opportunities=int(enabled.sum())*n,used=use.sum(),used_pct=100*use.mean(),
                eligible_pct=100*use[enabled].mean() if enabled.any() else None,
                repaired=(use*(delta>0)).sum(),harmed=(use*(delta<0)).sum(),
                net=(use*delta).sum(),full_net=int(delta.sum()),vs_full_pp=-100*(skip*delta).mean(),
                disagreements=disagree.sum(),disagreement_pct=100*disagree.mean(),
                any_model_pct=100*obj.mean(),bound_pct=100/(k+1),
                expected_random_net=(use.mean(1)*delta.sum(1)).sum())
