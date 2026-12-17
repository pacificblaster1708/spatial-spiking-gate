"""Consistency checks, explicit missing-cell reporting and a compact return archive."""
from pathlib import Path
import json
import os
import shutil
import tempfile
import copy
import zipfile

import numpy as np

from benchmark_data import fingerprint
from evidence import __main__ as launch
from evidence import dense,alignment
from evidence.report import export,load_scores
from evidence.stats import load_json,write_csv
from experiment import save
from recovery_data import CLASSES,COUNTS
from recovery_model import CHOICES
from h100_suite import expected,scope,CLS,SEG,SEEDS,EXTENDED


def require(condition,message):
    if not condition:
        raise ValueError(message)


def same(x,y):
    return np.array_equal(x,y)


def validate_npz(path,ref,cols,wanted=()):
    x=load_scores(path)
    ids,y=x["ids"],x["labels"]
    require(same(ids,ref[0]) and same(y,ref[1]),"Incorrect row identities or labels")
    require(len(ids)==len(np.unique(ids)) and y.shape==(len(ids),),"Invalid evaluation IDs")
    require(set(wanted)<=x.keys(),"Missing outputs "+str(set(wanted)-x.keys()))
    for k,v in x.items():
        if k not in ("ids","labels","base_margin","calibration_ids"):
            require(v.shape==(len(y),cols) and np.isfinite(v).all(),"Invalid logits "+k)
    return x


def check_scores(x,stats):
    for k,r in stats.items():
        n=int((x[k].argmax(1)==x["labels"]).sum())
        require(n==r["correct"] and abs(100*n/len(x[k])-r["oa"])<1.e-7,"Score mismatch "+k)


def split(path):
    f=load_scores(path)
    ids=np.concatenate([f[k] for k in ("train","val","test")])
    require(len(ids)==len(np.unique(ids)),"Overlapping train/validation/test IDs")
    return f


class Inspector:
    def __init__(self,a):
        self.a=a
        self.source=launch.source()
        self.energy=[]
        self.classes=CLASSES
        self.counts=COUNTS
        self.epochs=300
        self.device="cuda"
        self.train_batch=32
        self.dense_batch=8
        self.eval_batch=8
        self.trials=50
        self.warmup=10
        self.labels={}
        self.dense_ids={}
        self.core={}
        self.common={}
        self.versions={}

    def shared(self,key,value):
        require(self.common.setdefault(key,value)==value,"Incompatible settings within "+str(key))

    def meter(self,key,s,scope,path=None,item=None):
        if item is None:
            item=load_json(path) if path and path.exists() else {"status":"skipped"}
        row=dict(dataset=key,seed=s,scope=scope,status=item["status"],reason=item.get("reason",""))
        if row["status"]=="measured":
            require(len(item["rows"])>0 and all(v["mJ_per_shape"]>0 for v in item["rows"]),
                    "Invalid board counter increments")
        self.energy.append(row)

    def save(self):
        if self.energy:
            write_csv(self.a.reports/"energy_status.csv",self.energy)
            print("Board counters measured:",sum(x["status"]=="measured" for x in self.energy),
                  "of",len(self.energy),"inspected scopes. See energy_status.csv.")
        else:
            write_csv(self.a.reports/"energy_status.csv",[dict(status="no records")])

    def classification(self,key,s,root):
        mf=load_json(root/"manifest.json")
        for k,v in dict(dataset=key,seed=s,device=self.device,epochs=self.epochs,source=self.source,
                        batch=self.train_batch,trials=self.trials,warmup=self.warmup,protocol="full").items():
            require(mf[k]==v,"Incorrect core setting "+k)
        self.shared(("core",key),(mf["xyz"],mf["gpu"]))
        sample="fps" if key in ("objbg","objonly","pb") else "first"
        training=self.a.out/f"{key}-native-{sample}-shuffled-s{s}"
        stage=training/"selection"
        final=training/"full"
        for k,p in dict(training=training/"manifest.json",outcome=final/"scores.npz",weights=final/"final.pt",
                        selection=stage/"best.pt",lock=stage/"locked.json").items():
            require(mf[k]==fingerprint(p),"Training fingerprint mismatch "+k)
        c=load_json(training/"manifest.json")
        require(c["seed"]==s and c["epochs"]==self.epochs and c["eval_batch"]==self.eval_batch
                and c["input"]["xyz_sha256"]==mf["xyz"] and c["training"]=="native","Training input changed")
        ids=split(training/"splits.npz")
        ntr,nte=self.counts[key]
        require(len(ids["train"])+len(ids["val"])==ntr and len(ids["test"])==nte,"Wrong split size")
        val=load_json(root/"validation.json")
        choice=max(CHOICES,key=lambda k:val["validation"][k]["correct"])
        decision=load_json(root/"clean_decision.json")
        report=load_json(root/"clean_report.json")
        require(val==load_json(stage/"locked.json") and decision["selection_sha256"]==mf["lock"],
                "Unverified validation lock")
        require(val["choice"]==decision["choice"]==report["choice"]==choice,"Selection mismatch")
        require(0<decision["stop_epoch"]==report["full_fit"]["epoch"]==val["checkpoint"]["epoch"]<=self.epochs,
                "Invalid refit horizon")
        raw=load_scores(final/"scores.npz")
        ref=(ids["test"],raw["labels"])
        z=validate_npz(root/"clean.npz",ref,self.classes[key],(*CHOICES,"joint_fixed","rate_fixed"))
        require(raw.keys()==z.keys() and all(same(raw[k],z[k]) for k in raw),"Clean copy differs")
        require(set(ref[1].tolist())==set(range(self.classes[key])),"Wrong label vocabulary")
        expected=self.labels.setdefault(key,ref)
        require(all(same(x,y) for x,y in zip(ref,expected)),"Seed identity mismatch")
        require(int((z[choice].argmax(1)==ref[1]).sum())==report["selected"]["correct"],"Wrong selected score")
        self.core[key,s]=mf
        self.alignment(key,root/"pair",False)
        route=load_json(root/"pair"/"route.json")
        require(len(route["rows"])==16,"Missing budget cell")
        q=validate_npz(root/"pair"/"route.npz",ref,self.classes[key],("fixed_20","regularized_20"))
        check_scores(q,{r["method"]+"_"+str(r["target_pct"]):r for r in route["rows"]})
        require(len(load_json(root/"dynamics.json")["layers"])==4,"Missing graph layer")
        timings=load_json(root/"timing.json")
        for size in ("1",str(self.eval_batch)):
            require(all(len(t["raw_ms"])==self.trials and min(t["raw_ms"])>0 for t in timings[size].values()),
                    "Timing sample count")
        self.meter(key,s,"system",root/"energy.json")
        self.meter(key,s,"controls",root/"controls"/"energy_ann_factor_matched_rt_factor_small.json")

    def alignment(self,key,root,detail):
        lock=load_json(root/"lock.json")
        report=load_json(root/"report.json")
        require(lock==report["locked"] and len(lock["grid"])==24,"Invalid ridge lock")
        for name in ("ordinary","regularized"):
            grid=[r for r in lock["grid"] if name=="regularized" or r["gamma"]==0]
            require(max(grid,key=lambda r:(r["hits"],-r["gamma"],-r["gain"]))==lock[name],
                    "Validation selection mismatch")
        need=["fast","regularized","ordinary","joint","independent","covariance","linear",
              *("shuffle_"+str(v) for v in alignment.SHUFFLES),
              *("gamma_"+str(v) for v in alignment.GAMMAS if v)]
        if detail:
            need+=["current","grid_2","grid_4"]+[p+str(i) for i in range(1,5) for p in ("only_L","drop_L")]
        x=validate_npz(root/"scores.npz",self.labels[key],self.classes[key],need)
        check_scores(x,report["scores"])
        with np.load(root.parent/"clean.npz",allow_pickle=False) as clean:
            require(same(x["joint"].argmax(1),clean["joint_fixed"].argmax(1)),"Fixed spatial head changed")

    def segment(self,key,s,arm,root):
        r=load_json(root/"report.json")
        meta=load_json(root/"config.json")
        for k,v in dict(task=key,seed=s,arm=arm,device=self.device,epochs=self.epochs,batch=self.dense_batch,
                        code=self.source,purpose="research",points=2048 if key=="part" else 1024).items():
            require(r[k]==meta[k]==v,"Invalid segmentation setting "+k)
        self.shared(("dense",key),(r["dataset_sha256"],r["gpu"]))
        test=split(root/"splits.npz")["test"]
        require(same(self.dense_ids.setdefault(key,test),test),"Incompatible dense split")
        x=load_scores(root/"predictions.npz")
        require(same(x["ids"],test) and x["pred"].shape==x["labels"].shape and len(x["pred"])==len(test),
                "Incorrect segmentation records")
        require(x["pred"].shape[1]==(2048 if key=="part" else 4096),"Incomplete point coverage")
        classes=50 if key=="part" else 13
        require(0<=x["pred"].min() and x["pred"].max()<classes,"Invalid part or semantic ID")
        stats=dense.metrics(key,x["pred"],x["labels"],x["categories"])
        require(stats==r["test"],"Dense metrics inconsistent")
        history=load_json(root/"history.json")
        require(len(history)==self.epochs and max(history,key=lambda h:h["validation"])["epoch"]==
                r["epoch"]==load_json(root/"locked.json")["epoch"],"Dense epoch selection")

    def verify(self,key,s,stage,arm,root,parts):
        for part in parts:
            if part.endswith(".json"):
                load_json(root/part)
        if stage=="core":
            return self.classification(key,s,root)
        if stage=="dense":
            return self.segment(key,s,arm,root)
        if stage=="sampling":
            run=self.a.out/arm
            config=load_json(run/"manifest.json")
            require(load_json(root/"manifest.json")["recovery"]==fingerprint(run/"manifest.json"),
                    "Sampling manifest changed")
            require(config["seed"]==s and config["input"]["dataset"]==key and config["epochs"]==self.epochs
                    and config["device"]==self.device,"Incorrect sampling protocol")
            require(load_json(root/"validation.json")==load_json(run/"selection"/"locked.json"),
                    "Sampling validation changed")
            return
        require((key,s) in self.core,"Missing native core")
        ids,y=self.labels[key]
        c=self.classes[key]
        if stage=="profile":
            from profile_routing import __file__ as file
            m=load_json(root/"manifest.json")
            report=load_json(root/"profile.json")
            require(report["verified"] and len(report["rows"])==4,"Profile replay did not verify")
            require(m["code"]==fingerprint(Path(file)) and m["group"]==list(SEEDS),"Profile source or group")
            seen=[]
            for i in range(2):
                z=load_scores(root/f"fold{i}.npz")
                mask=np.isin(ids,z["ids"])
                lookup=dict(zip(ids,y))
                ref=(z["ids"],np.array([lookup[j] for j in z["ids"]]))
                validate_npz(root/f"fold{i}.npz",ref,c,("fast","joint_full","regularized_routed"))
                require(same(np.sort(ids[~mask]),np.sort(z["calibration_ids"])),"Non-disjoint calibration")
                seen.extend(z["ids"])
                self.meter(key,s,"fold"+str(i),item=load_json(root/f"fold{i}.json")["energy"])
            require(same(np.sort(seen),np.sort(ids)),"Fold coverage mismatch")
        elif stage=="mechanism":
            self.alignment(key,root,True)
        elif stage=="controls":
            r=load_json(root/"report.json")
            mf=self.core[key,s]
            if arm in EXTENDED:
                from review_training import __file__ as file
                mf=dict(mf,extended_code=fingerprint(Path(file)))
            require(r["arm"]==arm and r["protocol"]=="holdout" and r["manifest"]==mf,"Control manifest")
            z=validate_npz(root/"predictions.npz",(ids,y),c,("logits",))
            check_scores(z,{"logits":r["scores"]})
            if arm!="native":
                history=load_json(root/"history.json")
                require(len(history)==self.epochs and max(history,key=lambda h:h["val_correct"])["epoch"]==
                        r["epoch"]==load_json(root/"locked.json")["epoch"],"Control epoch selection")
        elif stage=="review" and arm=="stages":
            r=load_json(root/"stages.json")
            require(r["status"]=="measured" and len(r["rows"])==44*self.trials,"CUDA event coverage")
        elif stage in ("review","stress"):
            if stage=="review":
                from review_probes import __file__ as file
                mf=load_json(root/"manifest.json")
                require(mf["source"]==fingerprint(Path(file)) and
                        mf["base"]==fingerprint(root.parent/"manifest.json"),"Probe source changed")
            r=load_json(root/(arm+".json"))
            x=validate_npz(root/(arm+".npz"),(ids,y),c,r["scores"])
            check_scores(x,r["scores"])
            if arm=="counterfactual":
                require(r["factual_mismatches"]==0,"Head intervention changed the factual prediction")
        else:
            raise ValueError(stage)


def deliver(a,rows):
    """Only numeric experiment files and explicit summaries leave the training host."""
    from review_tables import derive
    bad=[r for r in rows if r["state"]=="invalid"]
    if bad:
        raise ValueError("Invalid records in audit.csv. The previous return ZIP has not been updated. "
                         "First issue: "+str(bad[0]))
    valid=[r for r in rows if r["state"]=="verified"]
    keys=list(a.datasets or CLS+SEG)
    missing=len(rows)-len(valid)
    summary=dict(datasets=keys,seeds=list(SEEDS),scope=scope(keys),verified=len(valid),missing=missing,
                 complete_requested_scope=not missing,
                 complete_seven_settings=not missing and set(keys)==set(CLS+SEG),
                 method="Full classification refits and distinct holdout controls",
                 energy_requested=a.energy,
                 note="Consult energy_status.csv before using any counter claims.")
    save(a.reports/"coverage.json",summary)
    additions={"checks/"+name:a.reports/name for name in ("audit.csv","energy_status.csv","coverage.json")}
    for p in (a.reports/"logs").glob("*.jsonl"):
        additions["checks/"+p.name]=p
    for row in valid:
        if row["stage"] not in ("core","sampling"):
            continue
        k,s=row["dataset"],row["seed"]
        sample="fps" if k in ("objbg","objonly","pb") else "first"
        stem=f"{k}-native-{sample}-shuffled-s{s}" if row["stage"]=="core" else row["arm"]
        for name in ("manifest.json","splits.npz","preflight.json","selection/history.jsonl",
                     "selection/validation.npz","selection/locked.json","full/history.jsonl"):
            path=a.out/stem/name
            if path.is_file():
                additions["history/"+stem+"/"+name]=path
    additions.update(derive(a,rows))
    # Isolate completed rows. A different run, a stray file in the evidence
    # root, or an in-progress arm must never enter this return package.
    allow={(r["dataset"],r["seed"],r["stage"],r["arm"]) for r in valid}
    with tempfile.TemporaryDirectory(prefix="verified-",dir=a.reports) as tmp:
        isolated=copy.copy(a)
        isolated.evidence=Path(tmp)
        for k,s,stage,arm,rel,parts in expected(a):
            if (k,s,stage,arm) not in allow:
                continue
            files=list(parts)
            if stage=="core":
                files+=["energy.json","controls/energy_ann_factor_matched_rt_factor_small.json"]
            for name in files:
                src=a.evidence/rel/name
                dest=isolated.evidence/rel/name
                if src.suffix not in (".json",".npz",".jsonl") or dest.exists() or not src.is_file():
                    continue
                dest.parent.mkdir(parents=True,exist_ok=True)
                try:
                    os.link(src,dest)
                except OSError:
                    shutil.copyfile(src,dest)
        export(isolated,pack=True,extras=additions)
    output=a.reports/"ssg-evidence.zip"
    with zipfile.ZipFile(output) as z:
        names=set(z.namelist())
        require(len(names)==len(z.namelist()) and set(additions)<=names,"Archive coverage failure")
        require(all(Path(k).suffix in (".json",".npz",".csv",".jsonl",".tex",".txt") for k in names),
                "Unexpected result type")
    sha=fingerprint(output)
    (a.reports/"ssg-evidence.sha256").write_text(sha+"  ssg-evidence.zip\n",encoding="ascii")
    print("Verified return ZIP",output,"sha256",sha,flush=True)
