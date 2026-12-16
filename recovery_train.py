"""Training and preflight. The evaluation optimizations never participate in SGD."""
import json
import random
import time
from types import SimpleNamespace

import torch

from data import augment
from experiment import loss_fn, model, read, save, sync, train
from recovery_model import predict


def settings(a):
    return SimpleNamespace(device=a.device, classes=a.classes, epochs=a.epochs,
                           lr=.1, batch=a.batch, points=a.points, suite="classification")


def preflight(c, data, a):
    """One real train update and same-weight equivalence check. No checkpoint is retained."""
    x, y, t, v, _ = data
    device = a.device
    torch.manual_seed(a.seed)
    net = model(c, a.classes).to(device).train()
    opt = torch.optim.SGD(net.parameters(), lr=.1, momentum=.9, weight_decay=1e-5)
    ids = t[:c["batch"]]
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sync(device)
    start = time.perf_counter()
    loss, _ = loss_fn(net, augment(x[ids].to(device)), y[ids].to(device), c)
    loss.backward()
    gradients = [p.grad for p in net.parameters() if p.grad is not None]
    norm = torch.stack([g.detach().norm() for g in gradients]).norm()
    if not torch.isfinite(loss) or not torch.isfinite(norm) or norm <= 0:
        raise ArithmeticError("Invalid preflight loss or gradients")
    opt.step()
    sync(device)
    report = {"batch": len(ids), "train_step_s": time.perf_counter() - start,
              "loss": float(loss.detach()), "gradient_norm": float(norm),
              "peak_training_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None}
    net.eval()
    pos = x[v[:a.eval_batch]].to(device)
    ref = predict(net, pos, "native")
    for key in ("factor", "fast"):
        z = predict(net, pos, key)
        if not torch.isfinite(z).all() or not torch.isfinite(ref).all():
            raise ArithmeticError("Invalid preflight predictions")
        report[key] = {"n": len(z), "max_abs_logit_diff": float((z - ref).abs().max()),
                       "disagree": int((z.argmax(1) != ref.argmax(1)).sum())}
    print("Preflight only, weights discarded", report, flush=True)
    return report


def select_checkpoint(root, c, meta, data, a):
    root.mkdir(exist_ok=True, parents=True)
    if len(data[2]) % c["batch"] == 1:
        raise ValueError("Choose a batch size without a singleton final training batch.")
    # The common trainer has the exact SGD, augmentation, loss, dropout and T=4
    # recurrence for 'native'. Its best epoch is decided by validation alone.
    return train(root, c, meta, data, settings(a), a.seed)


def full_fit(root, c, meta, x, y, ids, a, stop):
    """Train from scratch, keeping the original cosine horizon and the locked stop epoch.

    No evaluation set or validation callback is accepted. Even a short final batch is used.
    """
    if not 1 <= stop <= a.epochs:
        raise ValueError("Invalid locked epoch")
    root.mkdir(exist_ok=True, parents=True)
    device = a.device
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    net = model(c, a.classes).to(device)
    opt = torch.optim.SGD(net.parameters(), lr=.1, momentum=.9, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=.001)
    last = root / "last.pt"
    history = []
    if last.is_file():
        state = read(last)
        if state["meta"] != meta or state["stop"] != stop:
            raise ValueError("Incompatible full-data resume")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        history = state["history"]
        torch.set_rng_state(state["rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(state["cuda"])
        del state
        print("Resuming full fit after epoch", len(history), flush=True)
    net.train()
    for epoch in range(len(history), stop):
        sync(device)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        lr = opt.param_groups[0]["lr"]
        total_loss = hits = 0.
        for rows in ids[torch.randperm(len(ids))].split(c["batch"]):
            pos = augment(x[rows].to(device))
            target = y[rows].to(device)
            opt.zero_grad(set_to_none=True)
            loss, z = loss_fn(net, pos, target, c)
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite full-data loss")
            loss.backward()
            opt.step()
            total_loss += float(loss.detach()) * len(rows)
            hits += int((z.argmax(1) == target).sum())
        sched.step()
        sync(device)
        elapsed = time.perf_counter() - start
        row = dict(epoch=epoch + 1, lr=lr, train_loss=total_loss / len(ids), train=hits / len(ids),
                   train_seconds=elapsed, objects_s=len(ids) / elapsed,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None)
        history.append(row)
        save(last, dict(meta=meta, stop=stop, model=net.state_dict(), optimizer=opt.state_dict(),
                        scheduler=sched.state_dict(), history=history, rng=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state() if device == "cuda" else None))
        save(root / "history.jsonl", "".join(json.dumps(r) + "\n" for r in history))
        print(f"Full training {epoch+1}/{stop}", row, flush=True)
    save(root / "history.jsonl", "".join(json.dumps(r) + "\n" for r in history))
    save(root / "final.pt", {"epoch": stop, "config": meta, "model_state_dict": net.state_dict()})
    return net.eval(), {"epoch": stop, "train_s": sum(r["train_seconds"] for r in history),
                        "train_peak_bytes": max(r["peak_allocated_bytes"] or 0 for r in history) or None}
