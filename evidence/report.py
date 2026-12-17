"""Export audit-ready CSV, a three-seed LaTeX table and a weight-free result bundle."""
from collections import defaultdict
import csv
import json
import hashlib
from pathlib import Path
import os
import zipfile

import numpy as np

from .stats import metrics, load_json, write_csv, paired_rows, class_rows, summarize


def load_scores(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def flatten_timing(records, ident, tag, report):
    for b,values in report.items():
        for name,t in values.items():
            records.append(dict(**ident,stage=tag,batch=int(b),method=name,
                **{k:v for k,v in t.items() if k not in ("raw_ms","samples_ms")}))


def summarize_groups(rows,keys,values):
    groups=defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    for key,g in groups.items():
        if len(set(x["seed"] for x in g))!=len(g):
            raise ValueError("Multiple records for one seed in "+str(key))
        row=dict(zip(keys,key))
        row["n_seeds"]=len(g)
        row["seeds"]=" ".join(str(v) for v in sorted(r["seed"] for r in g))
        for k in values:
            a=[r[k] for r in g if r.get(k) is not None]
            if len(a)==len(g):
                row[k],row[k+"_sd"]=summarize(a)
        yield row


def write_tex(folder,rows,paired):
    """Include full three-seed GPU rows only. Partial runs stay in the CSV files."""
    names={"objbg":"OBJ-BG","objonly":"OBJ-ONLY","pb":"PB-T50-RS","m10":"ModelNet10","m40":"ModelNet40"}
    out=[r"% Automatically generated. Values below are native-training measurements only."]
    for protocol in ("full","holdout"):
        index={(r["dataset"],r["stage"],r["method"]):r for r in rows
               if r["protocol"]==protocol and r["seeds"]=="0 1 2" and r["device"]=="cuda"
               and r["epochs"]==300}
        blocks=[]
        for d in names:
            fields=[("clean","native"),("clean","fast"),("clean","locked"),("pair","ordinary"),("pair","regularized")]
            if not all((d,*k) in index for k in fields):
                continue
            vals=[index[(d,*k)] for k in fields]
            cells=[names[d]]+[f"{r['oa']:.2f}"+r"$\pm$"+f"{r['oa_sd']:.2f}" for r in vals]
            blocks.append(" & ".join(cells)+r"\\")
        if blocks:
            out.extend([r"\begin{table*}[t]\centering\small",
                r"\caption{Native training, "+protocol+r" protocol. Overall accuracy (\%) across seeds 0, 1 and 2. "
                r"Locked is the original validation choice. Ridge and Penalized use identical gain grids. "
                r"Penalized also selects the regularization strength on validation.}",
                r"\begin{tabular}{@{}lrrrrr@{}}\toprule",
                r"Dataset & Native & Fast & Locked & Ridge & Penalized\\\midrule",
                *blocks,r"\bottomrule\end{tabular}\end{table*}"])
    (folder/"native-results.tex").write_text("\n".join(out)+"\n",encoding="utf8")


def export(a,pack=False,extras=None):
    report=a.reports
    report.mkdir(parents=True,exist_ok=True)
    raw=defaultdict(list)
    pairs=defaultdict(list)
    config={}
    policies=defaultdict(list)
    for run in sorted(a.evidence.glob("*/*/s*/manifest.json")):
        clean=run.parent
        if not (clean/"clean.npz").exists():
            continue
        mf=load_json(run)
        index=dict(protocol=mf["protocol"],dataset=mf["dataset"],device=mf["device"],
                   epochs=mf["epochs"],seed=mf["seed"])
        group=tuple(index.values())[:-1]
        fixed=tuple(mf[k] for k in ("source","training","xyz","batch","trials","warmup","gpu"))
        # The training manifest includes the seed and must differ between runs.
        shared=fixed[:1]+fixed[2:]
        if group in config and config[group]!=shared:
            raise ValueError("Mixed source/data/hardware/settings for "+str(group))
        config[group]=shared
        base=load_scores(clean/"clean.npz")
        ids,y=base["ids"],base["labels"]
        ref=load_json(clean/"clean_report.json")
        base["locked"]=base[ref["choice"]]
        def read_head(stage,zs,comparisons):
            if not np.array_equal(ids,zs["ids"]) or not np.array_equal(y,zs["labels"]):
                raise ValueError("Object alignment error "+stage)
            for name,z in zs.items():
                if name in ("ids","labels","base_margin"):
                    continue
                raw["clean"].append(dict(**index,stage=stage,method=name,**metrics(z,y)))
            for left,right in comparisons:
                record=(index["seed"],ids,y,zs[left].argmax(1),zs[right].argmax(1))
                pairs[group+(stage,left,right)].append(record)
        read_head("clean",base,[("native","locked"),("native","fast"),("fast","joint"),
                  ("additive","joint"),("rate_fixed","joint_fixed"),("pool","spatial_pool")])
        raw["decisions"].append(dict(**index,choice=ref["choice"],spatial_active=ref["spatial_active"],
                 selected_oa=ref["selected"]["oa"],historical_target=ref["historical_oa_pct"],
                 gap_pp=ref["delta_historical_pp"],mac_reduction_pct=ref["selected_mac_reduction_pct"],
                 b1_speedup=ref["speedup_b1"],selected_epoch=ref["selection"]["epoch"]))
        cost=load_json(clean/"clean_cost.json")
        for method,row in cost["macs"].items():
            raw["macs"].append(dict(**index,method=method,**row))
        flatten_timing(raw["timing"],index,"core",{b:t["methods"] for b,t in cost["timing"].items()})
        for stage in ("pair","mechanism"):
            p=clean/stage
            if not (p/"report.json").exists():
                continue
            z=load_scores(p/"scores.npz")
            tests=[("fast","regularized"),("ordinary","regularized"),("joint","regularized"),
                   ("joint","gamma_1.0")]
            tests.extend((k,"joint") for k in z if k not in ("ids","labels","joint","regularized","ordinary")
                         and not k.startswith("gamma_"))
            read_head(stage,z,tests)
            lock=load_json(p/"lock.json")
            raw["validation_grid"].extend(dict(**index,stage=stage,**r) for r in lock["grid"])
            if stage=="pair":
                for candidate in ("joint","regularized"):
                    policies[group+(candidate,)].append((index["seed"],ids,y,z["fast"],z[candidate],
                        True if candidate=="joint" else bool(lock["regularized"]["gain"])))
            if (p/"route.json").exists():
                rt=load_json(p/"route.json")
                raw["routing"].extend(dict(**index,**r) for r in rt["rows"])
                flatten_timing(raw["timing"],index,"routing",rt["timing"])
                z=load_scores(p/"route.npz")
                read_head("routing",z,[("fixed_100","fixed_20"),("regularized_100","regularized_20"),
                                       ("fast","regularized_20"),("fixed_100","fixed_perp"),
                                       ("regularized_100","regularized_perp")])
        for path in sorted((clean/"profiles").glob("*/profile.json")):
            profile=load_json(path)
            audit=dict(**index,model_group=profile["group"],verified=profile["verified"])
            for row in profile["rows"]:
                raw["profile_decisions"].append(dict(**audit,**row))
            for fold in range(2):
                run=load_json(path.parent/f"fold{fold}.json")
                tag=dict(**audit,fold=fold)
                flatten_timing(raw["profile_timing"],tag,"two_fold",run["timing"])
                meter=run["energy"]
                if meter["status"]=="measured":
                    raw["profile_energy"].extend(dict(**tag,status="measured",**r) for r in meter["rows"])
                else:
                    raw["profile_energy"].append(dict(**tag,**meter))
        if (clean/"timing.json").is_file():
            flatten_timing(raw["timing"],index,"system",load_json(clean/"timing.json"))
        if (clean/"energy.json").is_file():
            energy=load_json(clean/"energy.json")
            if energy["status"]=="measured":
                raw["energy"].extend(dict(**index,status="measured",**r) for r in energy["rows"])
            else:
                raw["energy"].append(dict(**index,**energy))
        if (clean/"dynamics.json").is_file():
            for r in load_json(clean/"dynamics.json")["layers"]:
                raw["dynamics"].append(dict(**index,**r))
        arm_scores=dict(ids=ids,labels=y)
        for path in sorted((clean/"controls").glob("*/report.json")):
            row=load_json(path)
            s=load_scores(path.parent/"predictions.npz")
            if not np.array_equal(s["ids"],ids) or not np.array_equal(s["labels"],y):
                raise ValueError("Control index mismatch")
            arm_scores[row["arm"]]=s["logits"]
            raw["controls"].append(dict(**index,fit="holdout",arm=row["arm"],epoch=row["epoch"],
                 train_seconds=row["training_s"],peak_bytes=row["peak_bytes"],**row["scores"]))
            flatten_timing(raw["timing"],index,"holdout_controls",row["timing"])
        for en in sorted((clean/"controls").glob("energy_*.json")):
            result=load_json(en)
            for r in result.get("rows",[dict(reason=result.get("reason","unavailable"))]):
                raw["control_energy"].append(dict(**index,fit="holdout",status=result["status"],
                        methods=" ".join(result["methods"]),**r))
        if "native" in arm_scores:
            pairs0=[("native",k) for k in arm_scores if k not in ("native","ids","labels")]
            pairs0.extend((l,k) for l,k in [("first","argmax"),("uniform","argmax"),
                          ("t1","argmax"),("factor_small","rt"),("factor","matched"),
                          ("matched","aligned1"),("matched_t1","aligned1"),("point_first","point_argmax"),
                          ("point_uniform","point_argmax"),("point_max","point_argmax"),
                          ("group_first","group_argmax"),("group_uniform","group_argmax"),
                          ("group_max","group_argmax"),("factor","consistency"),
                          ("matched_t2","matched"),("t2","matched_t2"),
                          ("factor","ann"),("factor","k10"),("factor","k40"),
                          ("factor","spatial"),("factor","xyz"),("factor","partial"),
                          ("t1","fixed_t1"),("factor","fixed"),("factor","fixed125"),
                          ("factor","fixed150"),("factor","leak")] if l in arm_scores and k in arm_scores)
            read_head("holdout_controls",arm_scores,pairs0)
        if (clean/"stress"/"clean_0.json").is_file():
            clean_scores=load_json(clean/"stress"/"clean_0.json")["scores"]
            for path in sorted((clean/"stress").glob("*.json")):
                cell=load_json(path)
                for method,row in cell["scores"].items():
                    raw["stress"].append(dict(**index,method=method,shift=cell["family"],
                       severity=cell["severity"],clean_drop=clean_scores[method]["oa"]-row["oa"],
                       vs_native=row["oa"]-cell["scores"]["native"]["oa"],**row))
                if cell["family"]=="order":
                    raw["order"].append(dict(**index,**{f"L{i+1}":v for i,v in enumerate(cell["bit_change_pct"])}))
    from . import calibration
    from .archive import score_controls
    for (pr,ds,device,epochs,method),sample in policies.items():
        records=sorted(sample,key=lambda v:v[0])
        ids,y=records[0][1:3]
        if any(not np.array_equal(row[1],ids) or not np.array_equal(row[2],y) for row in records):
            raise ValueError("Mismatched calibration units for "+ds)
        tag=dict(protocol=pr,dataset=ds,device=device,epochs=epochs,method=method,
                 seed_ids=" ".join(str(row[0]) for row in records))
        inputs=([r[3] for r in records],[r[4] for r in records],y,[r[5] for r in records])
        raw["replay_controls"].extend(dict(**tag,**r) for r in score_controls(*inputs))
        raw["replay_exact"].extend(dict(**tag,**r) for r in calibration.exact(*inputs))
        raw["replay_crossfit"].extend(dict(**tag,**r) for r in calibration.replay(*inputs))
    for (pr,ds,device,epochs,stage,ref,candidate),sample in pairs.items():
        rows=sorted(sample,key=lambda v:v[0])
        first=rows[0]
        if any(not np.array_equal(r[1],first[1]) or not np.array_equal(r[2],first[2]) for r in rows):
            raise ValueError(f"Different object IDs across seeds for {ds}")
        info=dict(protocol=pr,dataset=ds,stage=stage,device=device,epochs=epochs,
                  reference=ref,candidate=candidate,seed_ids=" ".join(str(r[0]) for r in rows))
        a0,b,y=[r[3] for r in rows],[r[4] for r in rows],first[2]
        raw["paired"].append(dict(**info,**paired_rows(a0,b,y)))
        raw["class_effects"].extend(dict(**info,**r) for r in class_rows(a0,b,y))
    for f in sorted((a.evidence/"sampling").glob("*/s*/*/validation.json")):
        obj=load_json(f)
        raw["sampling"].append(dict(run=f.parent.name,choice=obj["choice"],
                epoch=obj["checkpoint"]["epoch"],**{k:r["oa"] for k,r in obj["validation"].items()}))
    for f in sorted((a.evidence/"dense").glob("*/seed_*/*/report.json")):
        obj=load_json(f)
        raw["dense"].append(dict(dataset=obj["task"],seed=obj["seed"],arm=obj["arm"],epoch=obj["epoch"],
                  epochs=obj["epochs"],gpu=obj["gpu"],**{k:v for k,v in obj["test"].items()
                  if isinstance(v,(float,int))}))
    groups=["protocol","dataset","device","epochs"]
    scores=["oa","macro","nll","brier","ece15"]
    for table,keys,values in [("clean",groups+["stage","method"],scores),
            ("stress",groups+["shift","severity","method"],scores+["clean_drop","vs_native"]),
            ("routing",groups+["method","target_pct"],scores+["realized_pct","delta_pp","expected_random_pp"]),
            ("timing",groups+["stage","batch","method"],["median_ms","p95_ms","objects_s"]),
            ("dense",["dataset","arm","gpu","epochs"],["class_miou","instance_miou","miou","oa"])]:
        raw[table+"_summary"]=list(summarize_groups(raw[table],keys,values))
    outputs=[]
    for name,rows in raw.items():
        if rows:
            file=report/(name+".csv")
            write_csv(file,rows)
            outputs.append(file)
    write_tex(report,raw["clean_summary"],raw["paired"])
    outputs.append(report/"native-results.tex")
    print("Reports",report,"completed classification runs:",len(raw["decisions"]),
          "dense:",len(raw["dense"]),flush=True)
    if pack:
        if not raw["decisions"] and not raw["dense"] and not raw["sampling"]:
            raise ValueError("No records to package")
        tmp=report/"ssg-evidence.zip.tmp"
        with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=5) as store:
            for p in outputs:
                store.write(p,"tables/"+p.name)
            for name,path in (extras or {}).items():
                if (not name.startswith(("tables/","history/","checks/")) or ".." in Path(name).parts
                        or path.suffix not in (".csv",".npz",".json",".jsonl",".txt")):
                    raise ValueError("Unexpected report attachment "+name)
                store.write(path,name)
            for p in sorted(a.evidence.rglob("*")):
                if p.is_file() and p.suffix in (".json",".npz",".jsonl") and not p.name.endswith(".tmp"):
                    store.write(p,"runs/"+p.relative_to(a.evidence).as_posix())
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None:
                raise IOError("Result archive verification failed")
        os.replace(tmp,report/"ssg-evidence.zip")
        print("Share",report/"ssg-evidence.zip",flush=True)
