"""Recompute the paper's retrospective tables from saved GPU predictions.

Usage: python -m evidence.archive /path/to/ssg_details.tgz --out reports/archive
No checkpoint, data set or model inference is needed. Nothing is extracted.
"""
import argparse
import io
import json
from pathlib import Path
import tarfile
import numpy as np
from . import calibration
from .stats import metrics, paired_rows, class_rows, summarize, write_csv

TASKS = ("m10", "m40", "objbg", "objonly", "pb")
PATHS = ("base", "xyz", "rate", "additive", "joint")



def score_controls(base, full, labels, active):
    """Matched label-free score comparisons, with the SAME any-model guarantee.

    Larger values denote greater confidence. The max-disagreement rule and
    output size are fixed. All policies use only base logits at inference.
    No policy is selected on these rows.
    """
    a,b = np.asarray(base,dtype=np.float64),np.asarray(full,dtype=np.float64)
    y=np.asarray(labels)
    enabled=np.asarray(active,dtype=bool)
    if (a.ndim!=3 or b.shape!=a.shape or a.shape[:2]!=(len(enabled),len(y)) or
             not np.array_equal(a[~enabled],b[~enabled])):
        raise ValueError("Misaligned frozen logits")
    n=len(y)//2
    pred=a.argmax(-1)
    post=b.argmax(-1)
    changes=pred!=post
    diff=(post==y).astype(int)-(pred==y).astype(int)
    g=calibration.gaps(a)
    centered=a-a.mean(-1,keepdims=True)
    z=a-a.max(-1,keepdims=True)
    logp=z-np.log(np.exp(z).sum(-1,keepdims=True))
    prob=np.exp(logp)
    scores={"margin":g,"relative":g/np.maximum(np.linalg.norm(centered,axis=-1),1.e-15),
            "probability_gap":calibration.gaps(prob),"confidence":prob.max(-1),
            "entropy":np.maximum(0.,1+(prob*logp).sum(-1)/np.log(a.shape[-1]))}
    for key,c in scores.items():
        maximum=np.where(changes,c,0.).max(0)
        skip=calibration.skip_probabilities(c,maximum,n)
        route=(1-skip)*enabled[:,None]
        err=calibration.skip_probabilities(maximum,maximum,n).mean()
        if err>1/(n+1)+1e-12:
            raise ArithmeticError("Any-model upper bound failed")
        yield dict(score=key,calibration=n,active=int(enabled.sum()),opportunities=len(y)*int(enabled.sum()),
                   used=route.sum(),eligible_pct=100*route[enabled].mean() if enabled.any() else None,
                   net=(diff*route).sum(),full_net=int(diff.sum()),disagreements=(skip*changes).sum(),
                   any_model_pct=100*err,bound_pct=100/(n+1))


def replay(source, out):
    out.mkdir(parents=True, exist_ok=True)
    allrows, comparison, classes, runs, heads, margins, health, dense, timing = ([] for _ in range(9))
    rays, budgets, replay_rows, temp_rows = [], [], [], []
    exact_rows, policies, dense_class, switches = [], [], [], []
    with tarfile.open(source, "r:gz") as tar:
        # Read each selected member once in archive order. Avoid repeated gzip seeks.
        keep = {}
        for f in tar:
            if f.isfile() and f.name.endswith(("scores.npz","config.json","report.json","locked.json",
                                               "machine.json","manifest.json","splits.npz","profiling.csv")):
                if f.name in keep or f.size > 64*1024*1024:
                    raise ValueError(f.name)
                keep[f.name] = tar.extractfile(f).read()
    def meta(name):
        return json.loads(keep[name])
    def npz(name):
        with np.load(io.BytesIO(keep[name]), allow_pickle=False) as pack:
            return {k:pack[k] for k in pack.files}
    for task in TASKS:
        preds = {k:[] for k in PATHS}
        gaps = []
        z0, z1, enabled = [], [], []
        for seed in range(3):
            path = f"runs/new_{task}_s{seed}/{task}/"
            prefix = path + f"seed_{seed}/matched/"
            scores = npz(prefix+"scores.npz")
            config = meta(prefix+"config.json")
            report = meta(prefix+"report.json")
            lock = meta(prefix+"locked.json")
            mf = meta(path+"manifest.json")
            split = npz(path+"splits.npz")
            if (config["device"] != "cuda" or config["seed"] != seed or config["epochs"] != 300
                    or config["recipe"]["kind"] != "matched" or config["recipe"]["points"] != 1024
                    or config["data"] != mf["dataset_sha256"] or config["recipe"]["steps"] != 4):
                raise ValueError("Unexpected run protocol")
            if not seed:
                y, ids = scores["labels"], scores["ids"]
                sha, original = mf["dataset_sha256"], split
            if (not np.array_equal(y, scores["labels"]) or not np.array_equal(ids, scores["ids"])
                    or not np.array_equal(ids, split["test"]) or len(set(ids)) != len(y)
                    or sha != mf["dataset_sha256"] or any(not np.array_equal(original[n],split[n]) for n in split)
                    or len(set(np.concatenate(list(split.values())))) != sum(map(len,split.values()))):
                raise ValueError("Split or identity mismatch")
            machine = meta(prefix+"machine.json")
            runs.append(dict(dataset=task,seed=seed,epoch=report["epoch"],gpu=machine.get("gpu"),
                             train=len(split["train"]),validation=len(split["val"]),test=len(y),
                             train_seconds=report["train_s"],train_peak_bytes=report["train_peak_bytes"],
                             sha256=sha))
            for method in PATHS:
                z = scores[method]
                r = metrics(z,y)
                if r["correct"] != report["test"][method]["correct"]:
                    raise ValueError("Recomputed accuracy did not match")
                par = lock["validation"][method]
                if par.get("gain",1.) == 0 and not np.array_equal(scores["base"],z):
                    raise ValueError("Inactive correction changed logits")
                allrows.append(dict(dataset=task,seed=seed,method=method,gain=par.get("gain"),
                                    ridge=par.get("lam"),val=par["oa"],**r))
                preds[method].append(z.argmax(1))
            z = np.asarray(scores["base"],dtype=np.float64)
            zj = np.asarray(scores["joint"],dtype=np.float64)
            # Orthogonal decomposition of the intervention after class centering.
            zc = z - z.mean(1,keepdims=True)
            residual = zj-z
            dc = residual-residual.mean(1,keepdims=True)
            beta = np.divide((zc*dc).sum(1), np.maximum((zc*zc).sum(1),1.e-30))
            parallel = zc*beta[:,None]
            rest = dc-parallel
            frac=float((parallel**2).sum()/max((dc**2).sum(),1.e-30)) if (dc!=0).any() else None
            rays.append(dict(dataset=task,seed=seed,coefficient=float(beta.mean()),
                    radial_share=frac,nonpositive=int((1+beta<=0).sum()),
                    orthogonal_only=metrics(z+rest,y)["oa"],
                    radial_only_nll=metrics(z+parallel,y)["nll"],
                    radial_only_ece=metrics(z+parallel,y)["ece15"]))
            z0.append(z)
            z1.append(zj)
            for method, zz in (("base",z),("joint",zj)):
                temp_rows.append(dict(dataset=task,seed=seed,method=method,**calibration.temperature_audit(zz,y)))
            p = z.argmax(1)
            two = np.partition(z, -2, axis=1)[:,-2:]
            gap = two.max(1)-two.min(1)
            width = np.ptp(zj-z,axis=1)
            stable = gap > width
            changed = (zj.argmax(1) != p)
            # Deterministic extrema, including errors, to audit the qualitative examples.
            post=zj.argmax(1)
            for kind,mask in (("repair",(p!=y)&(post==y)),("harm",(p==y)&(post!=y)),
                              ("exchange",changed&(p!=y)&(post!=y))):
                where=np.flatnonzero(mask)
                if len(where):
                    ix=where[gap[where].argmax()]
                    switches.append(dict(dataset=task,seed=seed,category=kind,rows=len(where),
                                test_index=int(ix),id=int(ids[ix]),truth=int(y[ix]),
                                original=int(p[ix]),revised=int(post[ix]),base_margin=gap[ix],
                                old_vs_new_base=z[ix,p[ix]]-z[ix,post[ix]],
                                old_vs_new_joint=zj[ix,p[ix]]-zj[ix,post[ix]]))
            if (stable & changed).any():
                raise ValueError("The deterministic margin bound was violated")
            for pc in (0,1,2,5,10,15,20,25,30,40,50,60,80,100):
                order=np.argsort(gap,kind="stable")[:int(np.ceil(len(y)*pc/100))]
                base_ok=p==y
                new_ok=zj.argmax(1)==y
                d0=int((~base_ok[order]&new_ok[order]).sum())
                d1=int((base_ok[order]&~new_ok[order]).sum())
                budgets.append(dict(dataset=task,seed=seed,percent=pc,n=len(p),routed=len(order),
                    fixed=d0,harmed=d1,changed=int(changed[order].sum()),delta=100*(d0-d1)/len(p),
                    expected_random=100*(int(new_ok.sum())-int(base_ok.sum()))*len(order)/len(p)**2))
            active = bool(lock["validation"]["joint"]["gain"])
            enabled.append(active)
            sharp = (1+beta)*gap > np.ptp(rest,axis=1)
            if (sharp & changed).any():
                raise ValueError("Direction-only margin inequality violated")
            margins.append(dict(directional_stable=int(sharp.sum()),dataset=task,seed=seed,active=int(active),n=len(y),stable=int(stable.sum()),
                                susceptible=int((~stable).sum()),flipped=int(changed.sum()),
                                wrong_eligible=int((~stable & (p!=y)).sum()),
                                base_errors=int((p!=y).sum())))
            gaps.append(gap)
            import csv
            for row in csv.DictReader(io.StringIO(keep[path+"profiling.csv"].decode())):
                timing.append(dict(**row, study_dataset=task, study_seed=seed))
        policies.extend(dict(dataset=task,**r) for r in score_controls(z0,z1,y,enabled))
        exact_rows.extend(dict(dataset=task,**r) for r in calibration.exact(z0,z1,y,enabled))
        replay_rows.extend(dict(dataset=task,**r) for r in calibration.replay(z0,z1,y,enabled))
        for name in PATHS:
            rows = [r for r in allrows if r["dataset"]==task and r["method"]==name]
            record = dict(dataset=task,method=name,active=sum(bool(r["gain"]) for r in rows))
            for k in ("oa","macro","nll","brier","ece15"):
                record[k],record[k+"_sd"] = summarize([r[k] for r in rows])
            heads.append(record)
        for ref in PATHS[:-1]:
            pair = paired_rows(preds[ref], preds["joint"], y)
            by_class = list(class_rows(preds[ref],preds["joint"],y))
            pair.update(lowest_omit=min(r["leave_out_pp"] for r in by_class),
                        highest_omit=max(r["leave_out_pp"] for r in by_class))
            comparison.append(dict(dataset=task,against=ref,**pair))
            classes.extend(dict(dataset=task,against=ref,**c) for c in by_class)
        # Per-seed ranks use only the original score gap. Descriptive, not a classifier.
        for i in range(5):
            fixes = harms = count = errors = 0
            for gap,ref,post in zip(gaps,preds["base"],preds["joint"]):
                ix = np.array_split(np.argsort(gap,kind="stable"),5)[i]
                a,b = ref[ix]==y[ix], post[ix]==y[ix]
                count+=len(ix)
                errors+=int((~a).sum())
                fixes+=int((~a & b).sum())
                harms+=int((a & ~b).sum())
            health.append(dict(dataset=task,quintile=i+1,n=count,errors=errors,fixed=fixes,harmed=harms))
    for task in ("part","s3dis"):
        for seed in range(3):
            path=f"runs/new_{task}_s{seed}/{task}/seed_{seed}/"
            run=meta(path+"report.json")
            if run["seed"]!=seed or run["device"]!="cuda":
                raise ValueError("Unexpected dense run")
            for name,value in run["test"]["per_category" if task=="part" else "per_class"].items():
                dense_class.append(dict(dataset=task,seed=seed,label=name,iou=value))
            dense.append(dict(dataset=task,seed=seed,gpu=run["gpu"],epoch=run["epoch"],
                         **{k:v for k,v in run["test"].items() if isinstance(v,(int,float))}))
    for key, rows in dict(dense_class=dense_class,switches=switches,score_controls=policies,exact=exact_rows,crossfit=replay_rows,temperature=temp_rows,run=runs,per_seed=allrows,paired=comparison,by_class=classes,
                          heads=heads,rays=rays,budgets=budgets,margin=margins,quintiles=health,dense=dense,timing=timing).items():
        write_csv(out/(key+".csv"),rows)
    print("Read 15 classification logs, 45 split arrays, and 6 dense reports.",out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive",type=Path)
    ap.add_argument("--out",type=Path,default=Path("reports/archive"))
    args=ap.parse_args()
    replay(args.archive,args.out)
