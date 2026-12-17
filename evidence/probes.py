"""Evaluation-only matched inference, perturbations, and optional GPU energy."""
import random
import time
from pathlib import Path
import numpy as np
import torch
from backbone import forward
from experiment import save, sync, read
from recovery_model import FIXED, fast_head, features, predict, to_device
from residual import apply
from .shifts import CELLS, SCHEDULE, corrupt
from .stats import metrics, save_npz, load_json


def paths(params, maps):
    # Do not duplicate a forward pass for each head.
    out = {k:(FIXED.get(k,k),v) for k,v in params.items()}
    for method, w in maps.items():
        out["pair_"+method] = ("joint",w)
    return out


@torch.inference_mode()
def score_batch(net, pos, models, choice):
    h = forward(net, pos, return_graph=True)
    z, pool = fast_head(net, h)
    zs = {"native":net(pos)["x"],"fast":z}
    feats = features(pos, h, pool, sorted({k for k,w in models.values() if w["gain"]}))
    for key,(part,w) in models.items():
        zs[key] = apply(z,feats[part],w) if w["gain"] else z
    zs["locked"] = zs[choice]
    return zs, h


@torch.inference_mode()
def stress(net, data, a, target, params, maps, choice, cells=CELLS):
    x, y, _, _, te = data
    folder=target/"stress"
    folder.mkdir(exist_ok=True)
    models={name:(part,to_device(w,a.device)) for name,(part,w) in paths(params,maps).items()}
    raw = x[te].numpy()
    ids = te.numpy()
    truth = y[te].numpy()
    for family, severity in [("clean",0), *cells]:
        name=f"{family}_{severity}"
        path=folder/(name+".json")
        if path.is_file() and (folder/(name+".npz")).is_file():
            continue
        arr=raw if family=="clean" else corrupt(raw,ids,family,severity)
        pred={}
        layer_flip=np.zeros(4,dtype=np.int64)
        layer_total=np.zeros(4,dtype=np.int64)
        for start in range(0,len(te),a.eval_batch):
            chunk=slice(start,start+a.eval_batch)
            pos=torch.from_numpy(arr[chunk]).to(a.device)
            scores,h=score_batch(net,pos,models,choice)
            for key,val in scores.items():
                pred.setdefault(key,[]).append(val.cpu())
            if family=="order":
                # Restore index order before comparing latent bits. See shifts.py.
                from .shifts import NAMES
                inv=np.stack([np.argsort(np.random.default_rng([314159,NAMES.index("order"),int(i)])
                                         .permutation(raw.shape[1])) for i in ids[chunk]])
                restored=h.gather(1,torch.as_tensor(inv,device=a.device).unsqueeze(2).expand_as(h))
                before=forward(net,torch.from_numpy(raw[chunk]).to(a.device),return_graph=True)
                for j,diff in enumerate((restored!=before).split((64,64,128,256),dim=2)):
                    layer_flip[j]+=int(diff.sum())
                    layer_total[j]+=diff.numel()
        arrays={k:torch.cat(v).numpy() for k,v in pred.items()}
        stats={k:metrics(v,truth) for k,v in arrays.items()}
        save_npz(folder/(name+".npz"),ids=ids,labels=truth,**arrays)
        result=dict(family=family,severity=severity,scores=stats,
                    parameter=SCHEDULE[family][severity-1] if family in SCHEDULE else None)
        if family=="order":
            result["bit_change_pct"]=(100*layer_flip/layer_total).tolist()
        save(path,result)
        print("Stress",name,"locked OA",round(stats["locked"]["oa"],3),flush=True)


@torch.inference_mode()
def timing(calls, sample, a):
    """Synchronized wall time, identical device-resident batches, shuffled order."""
    out={}
    for size in sorted({1,a.eval_batch}):
        if size > len(sample):
            raise ValueError("Need more timing inputs")
        raw={k:[] for k in calls}
        mem={k:[] for k in calls}
        rng=random.Random(5567)
        for trial in range(a.warmup+a.trials):
            start=rng.randrange(len(sample)-size+1)
            x=sample[start:start+size]
            for k in rng.sample(list(calls),len(calls)):
                sync(a.device)
                if a.device=="cuda":
                    torch.cuda.reset_peak_memory_stats()
                    baseline=torch.cuda.memory_allocated()
                t=time.perf_counter()
                z=calls[k](x)
                sync(a.device)
                elapsed=1000*(time.perf_counter()-t)
                if not torch.isfinite(z).all():
                    raise ValueError("Nonfinite timing output")
                if trial>=a.warmup:
                    raw[k].append(elapsed)
                    if a.device=="cuda":
                        mem[k].append(int(torch.cuda.max_memory_allocated()-baseline))
                del z
        out[str(size)]={k:dict(median_ms=float(np.median(v)),p95_ms=float(np.percentile(v,95)),
                              objects_s=1000*size/float(np.median(v)),raw_ms=v,
                              incremental_peak_bytes=max(mem[k]) if mem[k] else None)
                        for k,v in raw.items()}
    return out


@torch.inference_mode()
def energy(calls,sample,a,rounds=5):
    """Device-level counter measurements only. No conversion from MACs."""
    if a.device!="cuda":
        return {"status":"unavailable","reason":"CUDA required"}
    try:
        import pynvml as nv
    except ImportError:
        return {"status":"unavailable","reason":"install nvidia-ml-py"}
    initialized=False
    try:
        nv.nvmlInit()
        initialized=True
        uuid=str(torch.cuda.get_device_properties(0).uuid)
        if uuid.startswith("MIG-"):
            return {"status":"unavailable","reason":"MIG deployment has no isolated board counter"}
        dev=nv.nvmlDeviceGetHandleByUUID(uuid if uuid.startswith("GPU-") else "GPU-"+uuid)
        counter=lambda:nv.nvmlDeviceGetTotalEnergyConsumption(dev)
        counter()
        ids=list(calls)
        samples=sample[:min(len(sample),128)].split(a.eval_batch)
        for f in calls.values():
            for _ in range(5):
                f(samples[0])
        rows=[]
        for r in range(rounds):
            for k in ids[r:]+ids[:r]:
                sync(a.device)
                start=counter()
                t=time.perf_counter()
                n=0
                while time.perf_counter()-t < 1.0:
                    for x in samples:
                        calls[k](x)
                        n+=len(x)
                    sync(a.device)
                elapsed=time.perf_counter()-t
                diff=counter()-start
                if diff<=0:
                    return {"status":"unavailable","reason":"nonpositive counter increment"}
                rows.append(dict(repeat=r,arm=k,n=n,seconds=elapsed,board_mJ=diff,mJ_per_shape=diff/n))
        return dict(status="measured",uuid=uuid,rows=rows,
                    scope="GPU board only, no idle subtraction. Use an exclusive allocation.")
    except (nv.NVMLError,AttributeError) as ex:
        return dict(status="unavailable",reason=str(ex))
    finally:
        if initialized:
            nv.nvmlShutdown()


def system_probe(net,data,a,root,params,maps,choice,measure_energy=False):
    x,_,_,va,_=data
    sample=x[va].to(a.device)
    pars={k:to_device(p,a.device) for k,p in params.items()}
    extra={k:to_device(p,a.device) for k,p in maps.items()}
    calls={"native":lambda p:predict(net,p,"native"),
           "factor_recurrent":lambda p:forward(net,p,kind="aptec"),
           "factor":lambda p:predict(net,p,"factor"),"fast":lambda p:predict(net,p,"fast"),
           "locked":lambda p:predict(net,p,choice,pars.get(choice)),
           "rate_fixed":lambda p:predict(net,p,"rate_fixed",pars["rate_fixed"]),
           "joint_fixed":lambda p:predict(net,p,"joint",extra["fixed"]),
           "pair_penalty_fixed":lambda p:predict(net,p,"joint",extra["penalty_fixed"]),
           "pair_regularized":lambda p:predict(net,p,"joint",extra["regularized"])}
    if not (root/"timing.json").is_file():
        save(root/"timing.json",timing(calls,sample,a))
    if measure_energy and (not (root/"energy.json").is_file() or
                           load_json(root/"energy.json")["status"]!="measured"):
        save(root/"energy.json",energy(calls,sample,a))


def work_counts(n=1024,k=20,t=4):
    """Additional counts in natural units. Do not add bytes or comparisons to MACs."""
    widths=[64,64,128,256]
    return dict(points=n,k=k,steps=t,graph_searches=4,
                distance_matrix_elements=4*n*n,selected_neighbor_indices=4*n*k,
                max_reductions_comparisons=n*(k-1)*sum(widths),
                graph_recurrent_updates=t*n*sum(widths),hard_comparisons=n*sum(widths),
                temporal_classifier_updates=t*(2048+512+256),
                logical_gathered_neighbor_values=n*k*sum(widths),
                logical_gathered_bytes_fp32=4*n*k*sum(widths),
                note="Logical volume, not measured DRAM traffic. Excludes sort implementation and caches.")
