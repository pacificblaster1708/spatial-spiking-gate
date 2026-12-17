"""H100 experiment driver. Existing native training directories remain compatible."""
import argparse
import gc
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import recover
from benchmark_data import fingerprint, prepare, check, SCANS
from recovery_data import prepare_data, CLASSES
from experiment import read, save
from backbone import build
from . import alignment, controls, dense, probes, routing
from .stats import load_json, metrics, save_npz

TASKS=("objbg","m40","m10","objonly","pb")
SEG=("part","s3dis")
MODES=("first","core","mechanism","stress","sampling","controls","dense","all","plan","report","pack","check")
ORDER=("first","core","mechanism","stress","sampling","controls","dense")


def parser(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=MODES,nargs="?",default="plan")
    p.add_argument("--data",type=Path,default=Path("data7"))
    p.add_argument("--out",type=Path,default=Path("runs/recovery"),help="Existing native training root")
    p.add_argument("--evidence",type=Path,default=Path("runs/evidence"))
    p.add_argument("--reports",type=Path,default=Path("reports/paper"))
    p.add_argument("--datasets",nargs="+",choices=TASKS+SEG)
    p.add_argument("--seeds",type=int,nargs="+")
    p.add_argument("--groups",choices=tuple(controls.FAMILIES),nargs="+",default=list(controls.FAMILIES))
    p.add_argument("--dense-arms",choices=dense.DENSE_ARMS,nargs="+",default=list(dense.DENSE_ARMS))
    p.add_argument("--protocol",choices=("full","holdout"),default="full")
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--offline",action="store_true")
    p.add_argument("--energy",action="store_true",help="Requires an exclusive physical GPU and working NVML counter")
    p.add_argument("--epochs",type=int,default=300)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--eval-batch",type=int,default=8)
    p.add_argument("--dense-batch",type=int,default=8)
    p.add_argument("--trials",type=int,default=50)
    p.add_argument("--warmup",type=int,default=10)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--scan-zip",type=Path)
    a=p.parse_args(argv)
    if min(a.epochs,a.eval_batch,a.trials,a.dense_batch,a.threads)<1 or a.batch<2 or a.warmup<0:
        p.error("Settings must be positive, with training batch >=2 and warmup >=0")
    if a.seeds is not None and (min(a.seeds)<0 or len(set(a.seeds))!=len(a.seeds)):
        p.error("Provide distinct nonnegative seeds")
    if a.mode=="first" and ((a.datasets and len(a.datasets)!=1) or (a.seeds and len(a.seeds)!=1)):
        p.error("first is one classification dataset and seed. Use core for multiple seeds.")
    if a.datasets:
        if a.mode=="dense" and any(d not in SEG for d in a.datasets):
            p.error("dense accepts part or s3dis")
        if a.mode in ("first","core","controls","mechanism","stress","check") and any(d in SEG for d in a.datasets):
            p.error("Use dense for the segmentation tasks")
        if a.mode=="sampling" and any(d not in SCANS for d in a.datasets):
            p.error("Sampling ablations apply to the three scan datasets")
    return a


def plan(a):
    modes=("core","mechanism","stress","sampling","controls","dense") if a.mode in ("all","plan") else (a.mode,)
    output=[]
    for mode in modes:
        defaults={"first":["objbg"],"check":["objbg"],"core":TASKS,"mechanism":["objbg","m40"],
                  "stress":TASKS,"controls":["objbg","m40"],"sampling":["objbg"],"dense":SEG}
        for key in dict.fromkeys(a.datasets or defaults[mode]):
            if (key in SEG)!=(mode=="dense") or (mode=="sampling" and key not in SCANS):
                continue
            for seed in a.seeds or ([0] if mode in ("first","check") else [0,1,2]):
                output.append((mode,key,seed))
    return output


def source():
    folder=Path(__file__).resolve().parent
    return {**recover.code_hashes(),**{"evidence/"+f.name:fingerprint(f)
            for f in sorted(folder.glob("*.py")) if f.name not in ("archive.py","report.py","test_suite.py")}}


def options(a,key,seed,mode="core",sampling=None,order="shuffled",training="native"):
    flags=["--dataset",key,"--seed",str(seed),"--training",training,"--order",order,
           "--protocol",a.protocol,"--data",str(a.data),"--out",str(a.out),"--device",a.device]
    if sampling:
        flags+=["--sampling",sampling]
    if a.scan_zip and key in SCANS:
        flags+=["--scan-zip",str(a.scan_zip)]
    for field in ("epochs","batch","eval_batch","trials","warmup","threads"):
        flags.extend(["--"+field.replace("_","-"),str(getattr(a,field))])
    if not a.offline:
        flags+=["--download"]
    if mode=="check":
        flags+=["--check-only"]
    if mode=="sampling":
        flags+=["--validation-only"]
    return recover.arguments(flags)


def directory(a,info):
    return a.out/f"{a.dataset}-{a.training}-{info['sampling']}-{a.order}-s{a.seed}"


def init(dest,conf):
    dest.mkdir(parents=True,exist_ok=True)
    file=dest/"manifest.json"
    if file.is_file():
        if load_json(file)!=conf:
            raise ValueError(f"Different study, weights or settings in {dest}. Set a fresh --evidence path.")
    else:
        save(file,conf)


def verify_existing(root,data,info,a):
    from experiment import recipe
    if load_json(root/"manifest.json")!=recover.config(a,recipe(a.training,a),info):
        raise ValueError(f"Recovery config mismatch in {root}. Use the exact original training settings.")
    with np.load(root/"splits.npz",allow_pickle=False) as ids:
        for name,expected in zip(("train","val","test"),data[2:]):
            if not np.array_equal(ids[name],expected.numpy()):
                raise ValueError("Split mismatch")


def study_one(root,data,info,a,opts,runtime,mode):
    x,y,tr,va,te=data
    stage=root/"selection"
    dest=root/a.protocol
    final_path=dest/"final.pt" if a.protocol=="full" else stage/"best.pt"
    baseline=load_json(dest/"report.json")
    decision=load_json(dest/"decision.json")
    if (decision["selection_sha256"]!=fingerprint(stage/"locked.json")
        or decision["choice"]!=baseline["choice"]):
        raise ValueError("Invalid clean selection lock")
    e=opts.evidence/a.protocol/a.dataset/f"s{a.seed}"
    conf=dict(training=fingerprint(root/"manifest.json"),outcome=fingerprint(dest/"scores.npz"),
              weights=fingerprint(final_path),selection=fingerprint(stage/"best.pt"),
              lock=fingerprint(stage/"locked.json"),source=source(),seed=a.seed,
              dataset=a.dataset,protocol=a.protocol,xyz=info.get("xyz_sha256"),device=a.device,
              trials=a.trials,warmup=a.warmup,gpu=runtime.get("gpu"),epochs=a.epochs,batch=a.batch)
    e.mkdir(parents=True,exist_ok=True)
    with recover.exclusive(e/".running"):
        init(e,conf)
        for file in ("report.json","cost.json","runtime.json","decision.json"):
            save(e/("clean_"+file),load_json(dest/file))
        lock=load_json(stage/"locked.json")
        save(e/"validation.json",lock)
        with np.load(dest/"scores.npz",allow_pickle=False) as old:
            if not np.array_equal(old["ids"],te.numpy()) or not np.array_equal(old["labels"],y[te].numpy()):
                raise ValueError("Predictions do not match planned evaluation rows")
            if not (e/"clean.npz").exists():
                save_npz(e/"clean.npz",**{k:old[k] for k in old.files})
        if mode=="controls":
            hold=e/"controls"/"native"
            if not (hold/"report.json").exists():
                hold.mkdir(exist_ok=True,parents=True)
                ref=build(a.classes,weights=stage/"best.pt").to(a.device).eval()
                from experiment import recipe
                c=recipe("native",a)
                logits,_=controls.evaluate(ref,x,y,te,a,c)
                save_npz(hold/"predictions.npz",ids=te.numpy(),labels=y[te].numpy(),logits=logits.numpy())
                tim=probes.timing({"native":lambda v:ref(v)["x"]},x[va].to(a.device),a)
                save(hold/"report.json",dict(arm="native",manifest=conf,protocol="holdout",
                      epoch=lock["checkpoint"]["epoch"],scores=metrics(logits.numpy(),y[te].numpy()),
                      timing=tim,training_s=lock["checkpoint"]["train_s"],
                      peak_bytes=lock["checkpoint"]["train_peak_bytes"]))
                del ref
            arms=list(dict.fromkeys(k for g in opts.groups for k in controls.FAMILIES[g]))
            for key in arms:
                controls.run_control(key,data,a,hold.parent/key,conf)
            if opts.energy:
                controls.energy_comparison(arms,hold.parent,stage/"best.pt",data,a)
            return
        detail=(mode=="mechanism")
        folder=e/("mechanism" if detail else "pair")
        folder.mkdir(exist_ok=True)
        # Reuse hyperparameters locked on the held-out validation split. Never
        # select from the refit, which has already seen the validation objects.
        selection=build(a.classes,weights=stage/"best.pt").to(a.device).eval()
        final=build(a.classes,weights=final_path).to(a.device).eval()
        if not (folder/"report.json").exists():
            result=alignment.study(selection,final,data,a,folder,detail)
        else:
            result=load_json(folder/"report.json")
        with np.load(folder/"scores.npz") as new,np.load(e/"clean.npz") as old:
            for k in ("ids","labels","fast"):
                if not np.array_equal(new[k],old[k]):
                    if k!="fast" or not np.allclose(new[k],old[k],rtol=1e-5,atol=1e-5):
                        raise ArithmeticError(f"Evaluation mismatch in {k}")
            if not np.array_equal(new["joint"].argmax(1),old["joint_fixed"].argmax(1)):
                raise ArithmeticError("Fixed joint reproduction changed top-1 labels")
        if not (e/"dynamics.json").exists():
            save(e/"dynamics.json",controls.dynamics(selection,x[va],a))
        if not (e/"work.json").exists():
            save(e/"work.json",probes.work_counts(a.points))
        maps=read(folder/"maps.pt")
        params=read((stage if a.protocol=="holdout" else dest)/"params.pt")
        if not detail:
            probes.system_probe(final,data,a,e,params,maps,decision["choice"],opts.energy)
            routing.run(final,data,a,folder,result["locked"],maps)
        if mode=="stress":
            probes.stress(final,data,a,e,params,maps,decision["choice"])
        print("Report",folder,"paired regularized",result["scores"]["regularized"]["oa"],
              "ordinary",result["scores"]["ordinary"]["oa"],flush=True)


def classify(opts,key,seed,mode,runtime):
    a=options(opts,key,seed,mode)
    data,info=prepare_data(a.data,key,a.device,a.sampling,a.order,a.download,a.scan_zip)
    root=directory(a,info)
    root.mkdir(exist_ok=True,parents=True)
    with recover.exclusive(root/".running"):
        recover.run(root,data,info,a,runtime)
        if mode!="check":
            verify_existing(root,data,info,a)
            study_one(root,data,info,a,opts,runtime,mode)


def sampling(opts,key,seed,runtime):
    for sample,order,training in (("fps","shuffled","native"),("first","shuffled","native"),
                    ("legacy","shuffled","native"),("legacy","stored","native"),("legacy","stored","matched")):
        a=options(opts,key,seed,"sampling",sample,order,training)
        data,info=prepare_data(a.data,key,a.device,sample,order,a.download,a.scan_zip)
        root=directory(a,info)
        root.mkdir(exist_ok=True,parents=True)
        with recover.exclusive(root/".running"):
            recover.run(root,data,info,a,runtime)
            verify_existing(root,data,info,a)
        out=opts.evidence/"sampling"/key/f"s{seed}"/root.name
        init(out,dict(recovery=fingerprint(root/"manifest.json")))
        save(out/"validation.json",load_json(root/"selection"/"locked.json"))


def dense_jobs(opts,key,seeds):
    if opts.offline:
        check(opts.data,[key])
    else:
        prepare(opts.data,[key])
    data=dense.load_dense(opts.data/key,key)
    for seed in seeds:
        for arm in opts.dense_arms:
            a=SimpleNamespace(task=key,arm=arm,epochs=opts.epochs,batch=opts.dense_batch,smoke=False,
                              hashes=source(),device=opts.device,out=opts.evidence/"dense")
            folder=a.out/key/f"seed_{seed}"/arm
            folder.mkdir(exist_ok=True,parents=True)
            with recover.exclusive(folder/".running"):
                dense.fit(a,data,seed)


def main(argv=None):
    a=parser(argv)
    if a.mode in ("pack","report"):
        from .report import export
        export(a,pack=a.mode=="pack")
        return
    jobs=plan(a)
    if a.mode=="plan":
        for kind in dict.fromkeys(m for m,k,s in jobs):
            subset=[(k,s) for m,k,s in jobs if m==kind]
            print(kind,len(subset),"dataset-seed pairs",subset)
        print("Control arms",list(dict.fromkeys(k for g in a.groups for k in controls.FAMILIES[g])))
        print("Dense arms",a.dense_arms)
        print("A plan does not start training.")
        return
    runtime=recover.environment(a)
    seen=set()
    for i,(mode,key,seed) in enumerate(jobs,1):
        print(f"[{i}/{len(jobs)}] {mode} {key} s{seed}",flush=True)
        if mode=="dense":
            if key in seen:
                continue
            dense_jobs(a,key,[s for m,k,s in jobs if m=="dense" and k==key])
            seen.add(key)
        elif mode=="sampling":
            sampling(a,key,seed,runtime)
        else:
            classify(a,key,seed,mode,runtime)
        gc.collect()
        if a.device=="cuda":
            torch.cuda.empty_cache()
    if a.mode!="check":
        from .report import export
        export(a,pack=False)


if __name__=="__main__":
    main()
