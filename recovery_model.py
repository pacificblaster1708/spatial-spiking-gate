"""Inference only. No approximations to the surrogate used for fitting the network."""
import math

import torch
import torch.nn.functional as F

from backbone import build, forward
from experiment import read
from residual import apply

# Break validation ties in a fixed order, with the uncorrected fast path first.
PARTS = ("rate", "pool", "xyz", "additive", "joint", "spatial_pool")
CHOICES = ("fast", "native", *PARTS)
# These two controls cannot win model selection. They stay active even if validation
# disables every correction, so the cost of genuine spatial coding is observable.
FIXED = {"rate_fixed": "rate", "joint_fixed": "joint"}
FIXED_GAIN = .5
FIXED_LAM = .3


def hard_steps(current):
    """Four-step head with the original subtractive reset, without boolean indexing.

    For finite inputs the firing threshold in rectified coordinates is in
    [0.5, 0.751). Both outer MPR branches are on the same side of the threshold
    as the extended middle tanh. This observation holds for testing spikes only.
    Replacing MPR with this expression in backward would change the gradients.
    """
    denom = 1. + .5 * current.sigmoid() + 1e-6
    mem = torch.zeros_like(current[0])
    spikes = []
    for x, th in zip(current.unbind(0), denom.unbind(0)):
        mem = mem + x
        rect = .5 * torch.tanh(3. * (mem - .5)) / math.tanh(1.5) + .5
        s = (rect / th > .5).to(current.dtype)
        mem = mem - s
        spikes.append(s)
    return torch.stack(spikes)


def fast_head(net, h):
    """Reuse the pooled analog currents before the temporal classifier."""
    if net.training:
        raise ValueError("The hard readout requires eval mode")
    m = net.model
    x = m.conv5(h.transpose(1, 2).unsqueeze(0))[0]
    pooled = torch.cat([F.adaptive_max_pool1d(x, 1), F.adaptive_avg_pool1d(x, 1)], 1).squeeze(-1)
    a = hard_steps(pooled.unsqueeze(0).expand(net.step, -1, -1))
    a = hard_steps(m.bn6(m.linear1(a)))
    a = hard_steps(m.bn7(m.linear2(a)))
    return m.linear3(a).mean(0), pooled


def features(pos, h, pooled, names):
    """Return only the requested features, sharing binning and marginal counts."""
    out = {}
    need = set(names)
    if need - set(PARTS):
        raise ValueError(f"Unknown feature(s): {need - set(PARTS)}")
    if "pool" in need or "spatial_pool" in need:
        out["pool"] = pooled
    if need.intersection(("rate", "additive", "spatial_pool")):
        out["rate"] = h.mean(1)
    if need.intersection(("xyz", "additive", "joint", "spatial_pool")):
        # Unit sphere coordinates are local to the SSG descriptor, never the graph input.
        x = pos - pos.mean(1, keepdim=True)
        x = x / x.norm(dim=-1, keepdim=True).amax(1, keepdim=True).clamp_min(1e-6)
        basis = (1 - (x.unsqueeze(-1) - x.new_tensor([-1., 0., 1.])).abs()).clamp_min(0)
        a, b, c = basis.unbind(2)
        bins = (a[..., None, None] * b[..., None, :, None] * c[..., None, None, :]).flatten(2)
        if need.intersection(("xyz", "additive", "spatial_pool")):
            out["xyz"] = bins.mean(1)
        if "additive" in need:
            out["additive"] = torch.cat([out["xyz"], out["rate"]], 1)
        if "joint" in need or "spatial_pool" in need:
            counts = torch.bmm(bins.transpose(1, 2), h) / h.size(1)
            out["joint"] = counts.flatten(1)
            if "spatial_pool" in need:
                # Within-object position/spike covariance, stripped of both marginal effects.
                cov = counts - out["xyz"].unsqueeze(-1) * out["rate"].unsqueeze(1)
                out["spatial_pool"] = torch.cat([pooled, cov.flatten(1)], 1)
    return {k: out[k] for k in names}


def balance_spatial(x, ntrain, split=2048):
    """Balance the two feature blocks using training-only centered RMS row norms.

    Return the multiplier to fold into the learned coefficient matrix at export.
    The second argument specifies the number of fitting rows at the front of x.
    """
    def rms(a):
        return (a - a.mean(0)).square().sum(1).mean().sqrt().clamp_min(1e-6)
    scale = rms(x[:ntrain, :split]) / rms(x[:ntrain, split:])
    return torch.cat([x[:, :split], x[:, split:] * scale], dim=1), scale


def to_device(p, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in p.items()}


@torch.inference_mode()
def predict(net, pos, name, params=None):
    """Predict from already sampled XYZ. No ridge or sketch work at zero gain."""
    if net.training:
        raise ValueError("Call net.eval() before inference")
    if name == "native":
        return net(pos)["x"]
    if name == "factor":
        return forward(net, pos)
    h = forward(net, pos, return_graph=True)
    z, pooled = fast_head(net, h)
    if name == "fast":
        return z
    name = FIXED.get(name, name)
    if name not in PARTS or not params:
        raise ValueError(f"Missing correction parameters for {name}")
    if params["gain"] == 0.:
        return z
    feat = features(pos, h, pooled, [name])[name]
    return apply(z, feat, params)


def load_bundle(path, device="cpu"):
    """Load a self-contained deployment file. The caller supplies sampled [B,1024,3] XYZ."""
    b = read(path)
    if b["format"] != "ssg-recovery-v1":
        raise ValueError("Unknown bundle format")
    net = build(b["input"]["classes"], k=20, steps=4)
    net.load_state_dict(b["model_state_dict"], strict=True)
    net = net.to(device).eval()
    params = to_device(b["params"], device)

    def classify(x):
        if x.ndim != 3 or x.shape[1:] != (b["input"]["points"], 3):
            raise ValueError("Input must be B x 1024 x 3 sampled XYZ")
        return predict(net, x.to(device=device, dtype=torch.float32), b["choice"], params)
    return classify, b["input"], b["choice"]
