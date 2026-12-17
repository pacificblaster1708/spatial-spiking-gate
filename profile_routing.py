"""Evaluate the actual calibrated top-1 routing rule on saved, frozen models.

Uses the same complementary folds as the descriptive replay. Each fold has its
own threshold. This is a secondary audit, never a source of model selection.
"""
import sys
from pathlib import Path
import numpy as np
import torch

import recover
from benchmark_data import fingerprint
from backbone import build
from experiment import read, save
from recovery_data import prepare_data
from recovery_model import to_device
from evidence import calibration, probes, routing
from evidence import __main__ as launch
from evidence.report import export, load_scores
from evidence.stats import load_json, save_npz, metrics


def inputs(options, dataset, seeds, data, info):
    """Validate row identities, model digests and original selection locks."""
    refs, first = [], None
    for seed in seeds:
        cfg=launch.options(options,dataset,seed)
        root=launch.directory(cfg,info)
        directory=options.evidence/options.protocol/dataset/f"s{seed}"
        if not (directory/"pair"/"report.json").exists():
            raise FileNotFoundError(f"Run paper.sh core for {dataset} seed {seed} first")
        launch.verify_existing(root,data,info,cfg)
        mf=load_json(directory/"manifest.json")
        weights=root/("full/final.pt" if options.protocol=="full" else "selection/best.pt")
        if (mf["seed"]!=seed or mf["dataset"]!=dataset or mf["protocol"]!=options.protocol
                or mf["weights"]!=fingerprint(weights) or mf["source"]!=launch.source()
                or mf["training"]!=fingerprint(root/"manifest.json")
                or mf["lock"]!=fingerprint(root/"selection"/"locked.json")):
            raise ValueError("Mismatched training input, code or frozen parameters")
        p=directory/"pair"
        scores=load_scores(p/"scores.npz")
        if not np.array_equal(scores["ids"],data[-1].numpy()) or not np.array_equal(
                scores["labels"],data[1][data[-1]].numpy()):
            raise ValueError("Point-cloud identity mismatch")
        if first is not None and not np.array_equal(first,scores["ids"]):
            raise ValueError("Different test ordering across fits")
        first=scores["ids"]
        refs.append(dict(seed=seed,config=cfg,directory=directory,scores=scores,
                         weights=weights,maps=p/"maps.pt"))
    return refs


@torch.inference_mode()
def measure(net, positions, labels, ids, scores, heads, thresholds, options, target):
    """Run real dynamic indexing and verify equivalence against stored full logits."""
    rows=[]
    for fold,(cal,test) in enumerate(calibration.folds(len(positions))):
        if len(test)<options.eval_batch:
            raise ValueError("The held-out fold must contain at least one full timing batch")
        x=positions[torch.as_tensor(test)].to(options.device)
        y=labels[test]
        base=scores["fast"][test]
        scalar=calibration.gaps(base)
        calls={"fast":lambda pos:routing.predict(net,pos,{"gain":0.},None)}
        expected={"fast":base}
        use={}
        for key,p in heads.items():
            tau=thresholds[key][fold]
            mask=(scalar<=tau)&bool(p["gain"])
            candidate=scores[key][test]
            expected[key+"_full"]=candidate
            expected[key+"_routed"]=np.where(mask[:,None],candidate,base)
            use[key]=mask
            calls[key+"_full"]=lambda pos,p=p:routing.predict(net,pos,p,None)
            calls[key+"_routed"]=lambda pos,p=p,t=tau:routing.predict(net,pos,p,t)
        actual={name:torch.cat([fn(chunk).cpu() for chunk in x.split(options.eval_batch)]).numpy()
                for name,fn in calls.items()}
        errors={k:int((actual[k].argmax(1)!=expected[k].argmax(1)).sum()) for k in actual}
        # Record even an adverse reproducibility result. No retuning or dropped rows.
        timings=probes.timing(calls,x,options)
        meter=probes.energy(calls,x,options) if options.energy else {"status":"skipped"}
        for key,p in heads.items():
            cheap=actual["fast"].argmax(1)
            all_labels=actual[key+"_full"].argmax(1)
            routed=actual[key+"_routed"].argmax(1)
            exact=(calibration.gaps(actual["fast"])<=thresholds[key][fold])&bool(p["gain"])
            masked=np.where(exact,all_labels,cheap)
            row=dict(fold=fold,head=key,threshold=thresholds[key][fold],
                     calibration_rows=len(cal),test_rows=len(test),gain=float(p["gain"]),
                     expected_calls=int(use[key].sum()),realized_calls=int(exact.sum()),
                     route_mismatch=int((masked!=routed).sum()),
                     disagreements=int((routed!=all_labels).sum()),
                     baseline_correct=int((cheap==y).sum()),full_correct=int((all_labels==y).sum()),
                     routed_correct=int((routed==y).sum()),
                     replay_label_mismatch=errors[key+"_routed"],
                     base_label_mismatch=errors["fast"],full_label_mismatch=errors[key+"_full"],
                     **metrics(actual[key+"_routed"],y))
            rows.append(row)
        for size in timings.values():
            for stat in size.values():
                stat["mean_ms"]=float(np.mean(stat["raw_ms"]))
        save_npz(target/f"fold{fold}.npz",ids=ids[test],calibration_ids=ids[cal],labels=y,**actual)
        save(target/f"fold{fold}.json",dict(fold=fold,timing=timings,energy=meter,
                                         replay_top1_mismatches=errors))
    return rows


def run(options, dataset, seeds, data, info, runtime):
    records=inputs(options,dataset,seeds,data,info)
    base=np.stack([r["scores"]["fast"] for r in records])
    cuts={}
    for head in ("joint","regularized"):
        full=np.stack([r["scores"][head] for r in records])
        cuts[head]=[calibration.threshold(base[:,ca],full[:,ca])
                    for ca,_ in calibration.folds(base.shape[1])]
    tag="-".join(map(str,seeds))
    fingerprint_set=[dict(seed=r["seed"],weights=fingerprint(r["weights"]),
                     maps=fingerprint(r["maps"]),scores=fingerprint(r["directory"]/"pair"/"scores.npz"))
                     for r in records]
    for r in records:
        root=r["directory"]/"profiles"/("seeds-"+tag)
        root.mkdir(parents=True,exist_ok=True)
        with recover.exclusive(root/".running"):
            manifest=dict(seed=r["seed"],models=fingerprint_set,cutoffs=cuts,
                     fold_key=calibration.SPLIT,group=seeds,code=fingerprint(Path(__file__)),
                     runtime=runtime,eval_batch=options.eval_batch,trials=options.trials,warmup=options.warmup)
            launch.init(root,manifest)
            ready=root/"profile.json"
            cached=ready.exists() and all((root/f"fold{i}.{suffix}").exists()
                                          for i in range(2) for suffix in ("npz","json"))
            if cached and (not options.energy or all(
                    load_json(root/f"fold{i}.json")["energy"]["status"]=="measured" for i in range(2))):
                print("Already profiled",root,flush=True)
                continue
            net=build(r["config"].classes,weights=r["weights"]).to(options.device).eval()
            maps=read(r["maps"])
            heads={h:to_device(maps[m],options.device) for h,m in
                          [("joint","fixed"),("regularized","regularized")]}
            z=r["scores"]
            out=measure(net,data[0][data[-1]],z["labels"],z["ids"],z,heads,cuts,options,root)
            save(ready,dict(rows=out,group=tag,cutoffs=cuts,verified=not any(
                 row[k] for row in out for k in ("route_mismatch","replay_label_mismatch",
                                                 "base_label_mismatch","full_label_mismatch"))))
            print("Profiled",root,flush=True)
            del net,maps,heads


def main(argv):
    options=launch.parser(["plan",*argv])
    runtime=recover.environment(options)
    seeds=sorted(options.seeds or [0,1,2])
    keys=[k for k in options.datasets or launch.TASKS if k in launch.TASKS]
    if not keys:
        print("Routing requires a classification dataset.")
        return
    for dataset in dict.fromkeys(keys):
        data,info=prepare_data(options.data,dataset,options.device,None,"shuffled",
                               False,options.scan_zip)
        run(options,dataset,seeds,data,info,runtime)
    export(options)


if __name__=="__main__":
    main(sys.argv[1:])
