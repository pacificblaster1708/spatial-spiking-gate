"""Measurements on frozen native fits. No labels enter fitting or routing here."""
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

from backbone import forward, cutoff, project, gather
from benchmark_data import fingerprint
from evidence import alignment, probes
from evidence import __main__ as launch
from evidence.stats import load_json, save_npz, metrics
from experiment import read, save
from recovery_model import fast_head, features, to_device
from residual import apply
import recover

ORDER_TRIALS=10
SUBSET_TRIALS=3
POINT_COUNTS=(256,512,768)
STAGES=("knn","projection_bn","gather","aggregation","threshold")
HEADS=("native","fast","joint","regularized","locked")


def cells(n=1024):
    return [("order",n,i) for i in range(ORDER_TRIALS)]+[
        ("subset",m,i) for i in range(SUBSET_TRIALS) for m in POINT_COUNTS if m<n]


def order_indices(ids,n,draw):
    # A subset of size m is the prefix of the same permuted cloud for every m.
    return np.stack([np.random.default_rng([46477,draw,int(i)]).permutation(n) for i in ids])


def summarize(logits,labels,reference):
    out={}
    for k,v in logits.items():
        pre=reference[k].argmax(1)
        now=v.argmax(1)
        out[k]=dict(**metrics(v,labels),flips=int((pre!=now).sum()),
             repairs=int(((pre!=labels)&(now==labels)).sum()),
             regressions=int(((pre==labels)&(now!=labels)).sum()))
    return out


@torch.inference_mode()
def repeated(net,x,ids,labels,params,maps,choice,reference,folder,a):
    """Actual recomputation, with shared object-specific permutations across fits."""
    n=x.size(1)
    # Only compute the locked descriptor and two spatial controls.
    models={k:(part,to_device(p,a.device)) for k,(part,p) in probes.paths(params,maps).items()
            if k in {choice,"pair_fixed","pair_regularized"}}
    for family,size,draw in cells(n):
        stem=folder/f"{family}_{size}_{draw}"
        if stem.with_suffix(".json").exists() and stem.with_suffix(".npz").is_file():
            continue
        index=torch.as_tensor(order_indices(ids,n,draw)[:,:size])
        record=defaultdict(list)
        diff=torch.zeros(4,dtype=torch.int64,device=a.device)
        for index0 in range(0,len(x),a.eval_batch):
            ix=slice(index0,index0+a.eval_batch)
            orig=x[ix].to(a.device)
            perm=index[ix].to(a.device)
            pos=orig.gather(1,perm[...,None].expand(-1,-1,3))
            logits,h=probes.score_batch(net,pos,models,choice)
            for name,key in zip(HEADS,("native","fast","pair_fixed","pair_regularized","locked")):
                record[name].append(logits[key].cpu())
            if family=="order":
                old=forward(net,orig,return_graph=True)
                mask=h!=old.gather(1,perm[...,None].expand_as(h))
                diff+=torch.stack([v.long().sum() for v in mask.split(alignment.CHANNELS,dim=-1)])
        z={k:torch.cat(v).numpy() for k,v in record.items()}
        save_npz(stem.with_suffix(".npz"),ids=ids,labels=labels,**z)
        ratios=(100*diff.cpu().numpy()/(len(x)*n*np.array(alignment.CHANNELS))).tolist()
        save(stem.with_suffix(".json"),dict(family=family,draw=draw,points=size,
             scores=summarize(z,labels,reference),changed_bit_pct=ratios if family=="order" else None))
        print(f"{family} {size} points draw {draw}",flush=True)
    # Separate multi-pass baseline. Its cost is ten full evaluations per cloud.
    totals={}
    for draw in range(ORDER_TRIALS):
        with np.load(folder/f"order_{n}_{draw}.npz",allow_pickle=False) as cached:
            if not np.array_equal(ids,cached["ids"]) or not np.array_equal(labels,cached["labels"]):
                raise ValueError("Order sweep row mismatch")
            for k in HEADS:
                totals[k]=totals.get(k,0.)+cached[k].astype(np.float64)/ORDER_TRIALS
    save_npz(folder/"ten_views.npz",ids=ids,labels=labels,**totals)
    save(folder/"ten_views.json",dict(family="mean_logits",draw=ORDER_TRIALS,points=n,
                                      scores=summarize(totals,labels,reference)))


def intervene(z,phi,h,idx,p):
    """Counterfactuals on a single fixed head, without a new intercept or refit."""
    full=alignment.joint(phi,h)
    product=phi.mean(1)[:,:,None]*h.mean(1)[:,None]
    def infer(value):
        return apply(z,value.flatten(1),p)
    out=dict(factual=infer(full),product=infer(product))
    for stream in alignment.SHUFFLES:
        out["permuted_"+str(stream)]=infer(alignment.joint(phi,alignment.shuffled(h,idx,stream)))
    pieces=full.split(alignment.CHANNELS,2)
    independent=product.split(alignment.CHANNELS,2)
    for layer in range(len(pieces)):
        replacement=torch.cat([independent[i] if i==layer else v for i,v in enumerate(pieces)],2)
        out[f"replace_L{layer+1}"]=infer(replacement)
    return out


@torch.inference_mode()
def counterfactual(net,x,ids,labels,p,expected,folder,a):
    if (folder/"counterfactual.json").exists() and (folder/"counterfactual.npz").exists():
        return
    vals=defaultdict(list)
    for i in range(0,len(x),a.eval_batch):
        sl=slice(i,i+a.eval_batch)
        pos=x[sl].to(a.device)
        h=forward(net,pos,return_graph=True)
        z=fast_head(net,h)[0]
        phi=alignment.lattice(alignment.normalize(pos))
        for k,v in intervene(z,phi,h,ids[sl],p).items():
            vals[k].append(v.cpu())
    logits={k:torch.cat(v).numpy() for k,v in vals.items()}
    ref=logits["factual"]
    stats=summarize(logits,labels,{k:ref for k in logits})
    save_npz(folder/"counterfactual.npz",ids=ids,labels=labels,**logits)
    save(folder/"counterfactual.json",dict(scores=stats,
          factual_mismatches=int((ref.argmax(1)!=expected.argmax(1)).sum()),
          max_abs_factual_gap=float(np.abs(ref-expected).max())))


def instrumented(net,pos,p,mark):
    """Mirror the static factored path. A marker follows each operation."""
    m=net.model
    x=pos
    bits=[]
    for level in range(1,5):
        layer=getattr(m,"conv"+str(level))
        idx=m.knn(x.transpose(1,2),m.k)
        mark(level,"knn")
        u,v=project(x,layer)
        bn=layer[1].bn3
        scale=bn.weight*torch.rsqrt(bn.running_var+bn.eps)
        u,v=u*scale,(v-bn.running_mean)*scale+bn.bias
        mark(level,"projection_bn")
        edges=gather(u,idx)
        mark(level,"gather")
        current=edges.max(2).values+v
        mark(level,"aggregation")
        x=(current>cutoff(net.step)).to(pos.dtype)
        bits.append(x)
        del edges
        mark(level,"threshold")
    h=torch.cat(bits,2)
    z=fast_head(net,h)[0]
    mark(0,"classifier")
    out=apply(z,features(pos,h,None,["joint"])["joint"],p)
    mark(0,"spatial")
    return out


@torch.inference_mode()
def stage_timing(net,sample,p,a):
    """CUDA stream intervals include launch gaps. Wall-clock timing is separate."""
    if a.device!="cuda":
        return dict(status="unavailable",reason="CUDA events required")
    from evidence.routing import predict
    rows=[]
    for batch in sorted({1,a.eval_batch}):
        events=[torch.cuda.Event(enable_timing=True) for _ in range(4*len(STAGES)+3)]
        for e in events:
            e.record()
        torch.cuda.synchronize()
        checks=0
        diff=0.
        rng=np.random.default_rng(7621)
        for trial in range(a.warmup+a.trials):
            start=int(rng.integers(0,len(sample)-batch+1))
            pos=sample[start:start+batch]
            names=[]
            def mark(layer,name):
                names.append((layer,name))
                events[len(names)].record()
            events[0].record()
            actual=instrumented(net,pos,p,mark)
            events[-1].synchronize()
            if trial>=a.warmup:
                for i,(layer,name) in enumerate(names):
                    rows.append(dict(batch=batch,trial=trial-a.warmup,layer=layer,
                                     operation=name,ms=events[i].elapsed_time(events[i+1])))
            target=predict(net,pos,p,None)
            diff=max(diff,float((actual-target).abs().max()))
            checks+=int((actual.argmax(1)!=target.argmax(1)).sum())
        if checks or diff>1.e-4:
            raise ArithmeticError(f"Profile path mismatch: top-1 {checks}, max abs {diff}")
    return dict(status="measured",rows=rows,checks="top-1 and logits vs fixed spatial",
                scope="CUDA event intervals. Includes launch gaps, excludes sampling and transfers.")


@torch.inference_mode()
def run(record,data,root,runtime):
    from backbone import build
    a=record["config"]
    r=record["directory"]
    folder=r/"review"
    folder.mkdir(exist_ok=True)
    with recover.exclusive(folder/".running"):
        params_path=root/("full" if a.protocol=="full" else "selection")/"params.pt"
        mf=dict(source=fingerprint(Path(__file__)),base=fingerprint(r/"manifest.json"),
                maps=fingerprint(record["maps"]),params=fingerprint(params_path),
                weights=fingerprint(record["weights"]),runtime=runtime,trials=a.trials,
                warmup=a.warmup,eval_batch=a.eval_batch)
        launch.init(folder,mf)
        net=build(a.classes,weights=record["weights"]).to(a.device).eval()
        maps=read(record["maps"])
        choice=load_json(r/"clean_report.json")["choice"]
        x,y,tr,va,te=data
        ids,labels=te.numpy(),y[te].numpy()
        with np.load(r/"clean.npz",allow_pickle=False) as f:
            reference=dict(native=f["native"],fast=f["fast"],locked=f[choice],
                           joint=record["scores"]["joint"],regularized=record["scores"]["regularized"])
        p=to_device(maps["fixed"],a.device)
        counterfactual(net,x[te],ids,labels,p,reference["joint"],folder,a)
        if not (folder/"stages.json").exists():
            save(folder/"stages.json",stage_timing(net,x[va].to(a.device),p,a))
        repeated(net,x[te],ids,labels,read(params_path),maps,choice,reference,folder,a)
