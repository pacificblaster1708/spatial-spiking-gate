"""Secondary contrasts for frozen interventions and paired segmentation."""
from collections import defaultdict
import math

import numpy as np

from evidence.dense import OWNER
from evidence.report import load_scores
from evidence.stats import load_json,write_csv,save_npz,paired_rows
from h100_suite import CLS,SEEDS

PRIMARY=(("native","locked"),("fast","joint"),("independent","joint"),("ordinary","regularized"))


def sign_pvalue(changes):
    """Exact two-sided sign randomization of seed-aggregated discordances.

    Swap both methods for all fits of a row together. Null assumption:
    independent row-level sign exchangeability conditional on magnitudes.
    """
    x=np.asarray(changes)
    if x.ndim!=2 or not np.isin(x,[-1,0,1]).all():
        raise ValueError("Expected per-seed correctness differences")
    gains=x.sum(0).astype(int)
    dist=np.ones(1)
    for step,n in zip(*np.unique(np.abs(gains),return_counts=True)):
        if not step:
            continue
        mass=np.zeros(2*step*n+1)
        mass[::2*step]=np.exp([math.lgamma(n+1)-math.lgamma(j+1)-math.lgamma(n-j+1)
                              -n*math.log(2) for j in range(n+1)])
        dist=np.convolve(dist,mass/mass.sum())
    dev=np.abs(np.arange(len(dist))-len(dist)//2)
    return min(1.,float(dist[dev>=abs(gains.sum())].sum()))


def holm(pvalues,total):
    p=np.asarray(pvalues)
    if total<len(p) or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError("Invalid test family")
    idx=np.argsort(p)
    out=np.empty(len(p))
    out[idx]=np.minimum(1,np.maximum.accumulate(p[idx]*(total-np.arange(len(p)))))
    return out


def contrasts(a,valid):
    rows=[]
    for k in CLS:
        if not all((k,s,"core","native") in valid for s in SEEDS):
            continue
        pairs=[]
        for s in SEEDS:
            root=a.evidence/"full"/k/f"s{s}"
            z=load_scores(root/"pair"/"scores.npz")
            clean=load_scores(root/"clean.npz")
            z.update(locked=clean[load_json(root/"clean_report.json")["choice"]],native=clean["native"])
            pairs.append(z)
        for ref,cand in PRIMARY:
            y=pairs[0]["labels"]
            b,c=(np.stack([r[name].argmax(1) for r in pairs]) for name in (ref,cand))
            delta=(c==y).astype(int)-(b==y)
            rows.append(dict(dataset=k,reference=ref,candidate=cand,
                     **paired_rows(b,c,y),p_row_swap=sign_pvalue(delta),
                     unit="stored row",dependent_augmentations=k=="pb"))
    for row,corr in zip(rows,holm([r["p_row_swap"] for r in rows],len(CLS)*len(PRIMARY))):
        row.update(holm20=corr,complete_family=len(rows)==20)
    return rows


def shape_scores(z):
    scores=[]
    owner=OWNER.numpy()
    for pred,y,c in zip(z["pred"],z["labels"],z["categories"]):
        values=[]
        for p in np.flatnonzero(owner==c):
            u=((pred==p)|(y==p)).sum()
            values.append(((pred==p)&(y==p)).sum()/u if u else 1.)
        scores.append(np.mean(values))
    return 100*np.array(scores)


def room_confusion(z,g):
    mat=np.zeros((int(g.max())+1,13,13),dtype=np.int64)
    for i in range(len(g)):
        code=z["labels"][i].astype(np.int64)*13+z["pred"][i]
        mat[g[i]]+=np.bincount(code,minlength=169).reshape(13,13)
    return mat


def room_score(q):
    d=q.diagonal(axis1=-2,axis2=-1)
    total=q.sum(-1)+q.sum(-2)-d
    ix=np.divide(d,total,out=np.full(d.shape,np.nan),where=total>0)
    return 100*np.stack([np.nanmean(ix,axis=-1),d.sum(-1)/q.sum((-2,-1))],axis=-1)


def dense_interval(task,ref,other,tags,draws=10000):
    """Resample the same units jointly across seeds and both arms."""
    rng=np.random.default_rng(381)
    gains=[]
    if task=="part":
        avg=np.mean(other-ref,axis=0)
        groups=[np.where(tags==c)[0] for c in np.unique(tags)]
        # Category-stratified resampling preserves the benchmark class mix.
        for i in range(0,draws,256):
            size=min(256,draws-i)
            means=np.stack([avg[rng.choice(g,size=(size,len(g)))].mean(1) for g in groups])
            gains.append(np.column_stack([means.mean(0),np.average(means,axis=0,
                                     weights=[len(g) for g in groups])]))
        stats=("class_miou","instance_miou")
        estimates=np.column_stack([np.stack([(other-ref)[:,ix].mean(1) for ix in groups]).mean(0),
                                    (other-ref).mean(1)])
        units=len(tags)
    else:
        units=ref.shape[1]
        # Block labels in one room are resampled together. Retain point weights.
        flat=np.concatenate([ref,other],axis=0).transpose(1,0,2,3).reshape(units,-1).astype(float)
        for i in range(0,draws,256):
            mult=rng.multinomial(units,np.full(units,1/units),size=min(256,draws-i))
            conf=(mult@flat).reshape(len(mult),2,len(ref),13,13)
            gains.append(np.diff(room_score(conf).mean(2),axis=1)[:,0])
        stats=("miou","oa")
        estimates=room_score(other.sum(1))-room_score(ref.sum(1))
    bounds=np.quantile(np.concatenate(gains),[.025,.975],axis=0)
    for j,name in enumerate(stats):
        yield dict(metric=name,unit="shape within category" if task=="part" else "room",
                   units=units,draws=draws,delta_pp=float(estimates[:,j].mean()),
                   sd_pp=float(estimates[:,j].std(ddof=1)) if len(estimates)>1 else None,
                   lo=bounds[0,j],hi=bounds[1,j])


def dense_tables(a,valid,tables,extra):
    for task in ("part","s3dis"):
        records=defaultdict(dict)
        ident=tags=room_id=None
        for k,s,stage,arm in sorted(valid):
            if k!=task or stage!="dense":
                continue
            d=a.evidence/"dense"/k/f"seed_{s}"/arm
            report=load_json(d/"report.json")
            sub=report["test"]["per_category" if k=="part" else "per_class"]
            for cat,value in sub.items():
                tables["dense_breakdown"].append(dict(dataset=k,seed=s,arm=arm,category=cat,iou=value))
            z=load_scores(d/"predictions.npz")
            if ident is None:
                ident=(z["ids"],z["categories"],z["labels"])
                tags=z["categories"]
            elif not all(np.array_equal(v,z[name]) for v,name in zip(ident,("ids","categories","labels"))):
                raise ValueError("Mismatched segmentation evaluation objects")
            if k=="part":
                records[arm][s]=shape_scores(z)
            else:
                if room_id is None:
                    names=np.array((a.data/k/"room_filelist.txt").read_text().split())[z["ids"]]
                    if not np.char.startswith(names,"Area_5_").all():
                        raise ValueError("Unexpected S3DIS test rooms")
                    room_id=np.unique(names,return_inverse=True)[1]
                    dest=a.reports/"block_to_room.npz"
                    save_npz(dest,ids=z["ids"],room=room_id)
                    extra["checks/block_to_room.npz"]=dest
                records[arm][s]=room_confusion(z,room_id)
            del z
        for arm,values in records.items():
            if arm=="spatial" or set(values)!=set(SEEDS) or set(records.get("spatial",{}))!=set(SEEDS):
                continue
            base=np.stack([values[s] for s in SEEDS])
            candidate=np.stack([records["spatial"][s] for s in SEEDS])
            for r in dense_interval(task,base,candidate,tags):
                tables["dense_intervals"].append(dict(dataset=task,reference=arm,candidate="spatial",**r))


def derive(a,rows):
    extra={}
    tables=defaultdict(list)
    valid={(r["dataset"],r["seed"],r["stage"],r["arm"]) for r in rows if r["state"]=="verified"}
    tables["primary_tests"]=contrasts(a,valid)
    for k,s,stage,arm in sorted(valid):
        prefix=dict(dataset=k,seed=s)
        if stage!="review":
            continue
        cell=load_json(a.evidence/"full"/k/f"s{s}"/"review"/(arm+".json"))
        if arm=="stages":
            groups=defaultdict(list)
            for item in cell["rows"]:
                groups[item["batch"],item["layer"],item["operation"]].append(item["ms"])
            for (b,i,t),v in groups.items():
                tables["stage_timing"].append(dict(**prefix,batch=b,layer=i,operation=t,
                    mean_ms=np.mean(v),median_ms=np.median(v),p95_ms=np.percentile(v,95),trials=len(v)))
        elif arm=="counterfactual":
            for kind,score in cell["scores"].items():
                tables["interventions"].append(dict(**prefix,condition=kind,**score))
        else:
            for kind,score in cell["scores"].items():
                tables["repeat_tests"].append(dict(**prefix,method=kind,family=cell["family"],
                   points=cell["points"],draw=cell["draw"],**score))
            if cell.get("changed_bit_pct"):
                tables["order_bits"].append(dict(**prefix,draw=cell["draw"],
                     **{f"L{i+1}":v for i,v in enumerate(cell["changed_bit_pct"])}))
    dense_tables(a,valid,tables,extra)
    for key,items in tables.items():
        if items:
            p=a.reports/(key+".csv")
            write_csv(p,items)
            extra["tables/"+p.name]=p
    return extra
