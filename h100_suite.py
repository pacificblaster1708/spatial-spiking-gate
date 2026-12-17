"""Fixed H100 study. The default command schedules the entire study on one GPU or several GPUs on the same host."""
import argparse
from collections import Counter
import csv
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

CLS=("objbg","m40","m10","objonly","pb")
SCAN=("objbg","objonly","pb")
SEG=("part","s3dis")
SEEDS=(0,1,2)
STANDARD=("t1","first","uniform","argmax","factor","matched","fixed","fixed125","fixed150",
          "leak","t2","t6","fixed_t1","matched_t1","aligned1","k10","k40","partial","xyz","spatial",
          "ann","factor_small","rt","point_max","point_first","point_uniform","point_argmax")
EXTENDED=("consistency","matched_t2","group_max","group_first","group_uniform","group_argmax")
DENSE=("spatial","global","time1","rate4","unrolled4","shuffle")
SHIFTS=tuple(f"{k}_{s}" for k in ("jitter","outliers","missing_uniform","occlusion","rotation",
           "stretch") for s in range(1,6))+("clean_0","order_0","jitter_then_occlusion_3",
                                           "occlusion_then_jitter_3")
REPEATS=tuple(f"order_1024_{j}" for j in range(10))+tuple(
    f"subset_{m}_{j}" for j in range(3) for m in (256,512,768))
STAGES=("core","profile","mechanism","review","stress")
MODES=("plan","status","check","first","main","full","resume","audit","pack","help","_step")
BASE_FILES=("manifest.json","clean.npz","clean_report.json","clean_decision.json","clean_runtime.json",
    "clean_cost.json","validation.json","timing.json","work.json","dynamics.json","pair/report.json",
    "pair/lock.json","pair/scores.npz","pair/maps.pt","pair/route.json","pair/route.npz")


def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=MODES,nargs="?",default="full")
    p.add_argument("--gpus",type=int,default=1,metavar="N",help="Schedule independent jobs over the first N visible GPUs on this host")
    p.add_argument("--datasets",nargs="+",choices=CLS+SEG)
    p.add_argument("--data",type=Path,default=Path("data7"))
    p.add_argument("--out",type=Path,default=Path("runs/recovery"))
    p.add_argument("--evidence",type=Path,default=Path("runs/evidence"))
    p.add_argument("--reports",type=Path,default=Path("reports/paper"))
    p.add_argument("--offline",action="store_true",help="Require cached data")
    p.add_argument("--scan-zip",type=Path)
    p.add_argument("--energy",action="store_true",help="Only on an exclusive GPU. Attempt NVML counters.")
    p.add_argument("--fail-fast",action="store_true",help="Stop at the first failed stage")
    p.add_argument("--hourly-rate",type=float,help="Optional cost per elapsed hour for recorded stages")
    p.add_argument("--job",nargs=3,help=argparse.SUPPRESS)
    a=p.parse_args(argv)
    if a.gpus<1:
        p.error("--gpus must be a positive integer")
    if a.mode=="help":
        p.print_help()
        raise SystemExit
    if a.mode=="_step" and not a.job:
        p.error("Missing step")
    if a.hourly_rate is not None and (not 0<=a.hourly_rate<1.e6):
        p.error("Invalid hourly rate")
    if a.mode=="first" and a.datasets and a.datasets!=["objbg"]:
        p.error("first is OBJ-BG seed 0. Use paper.sh first for another dataset.")
    if a.mode=="main" and a.datasets and any(k in SEG for k in a.datasets):
        p.error("main is classification only. For dense tasks use full --datasets part s3dis")
    if len({x.resolve() for x in (a.out,a.data,a.reports,a.evidence)})!=4:
        p.error("Use four distinct directories")
    return a


def plan(a):
    selected=a.datasets or CLS+SEG
    tasks=[k for k in CLS if k in selected]
    if a.mode=="first":
        return [("core","objbg",0)]
    if a.mode=="check":
        return [("check",k,-1) for k in CLS+SEG if k in selected]
    jobs=[]
    for stage in STAGES:
        for k in tasks:
            for seed in ((-1,) if stage=="profile" else SEEDS):
                jobs.append((stage,k,seed))
    if a.mode=="main":
        return jobs
    # Mechanism and throughput controls on the two primary settings precede
    # transfer to other datasets. All choices are fixed before reading scores.
    for stage in ("critical","sampling","dense","remaining","extended"):
        for k in CLS+SEG:
            if k not in selected or ((k in SEG)!=(stage=="dense")):
                continue
            if stage=="critical" and k not in ("m40","objbg"):
                continue
            if stage=="sampling" and k not in SCAN:
                continue
            for seed in SEEDS:
                jobs.append((stage,k,seed))
    return jobs


def scope(keys):
    nc=len(set(keys).intersection(CLS))*3
    ns=len(set(keys).intersection(SCAN))*3
    nd=len(set(keys).intersection(SEG))*3
    return dict(native=nc,additional_preprocessing=4*ns,
                holdout_controls=(len(STANDARD)+len(EXTENDED))*nc,
                dense=nd*len(DENSE),refits=nc,stress_cells=len(SHIFTS)*nc,
                order_and_size_cells=len(REPEATS)*nc)


def print_plan(a):
    keys=a.datasets or CLS+SEG
    print("Requested settings:",", ".join(keys)," | seeds 0, 1, 2")
    counts=scope(keys)
    fits=sum(counts[k] for k in ("native","additional_preprocessing","holdout_controls","dense"))
    for k,n in counts.items():
        print(f"  {k:26s} {n}")
    print(f"Full schedule: {fits} fits at 300 epochs plus {counts['refits']} refits to locked epochs.")
    print("Each native refit uses the selected epoch and the initial cosine horizon.")
    print("Controls:",", ".join(STANDARD+EXTENDED))
    print("Dense:",", ".join(DENSE))
    print("Launch groups:",dict(Counter(stage for stage,k,s in plan(a))))
    if a.gpus>1:
        from h100_parallel import describe
        describe(a,plan(a))
    print("No training started. Use main for the classification evidence without extra backbone fits.")


def sample_names(k,seed):
    return [f"{k}-{train}-{sample}-{order}-s{seed}" for sample,order,train in (
        ("fps","shuffled","native"),("first","shuffled","native"),("legacy","shuffled","native"),
        ("legacy","stored","native"),("legacy","stored","matched"))]


def expected(a):
    """Names and relative file sets. Never count a report without its predictions."""
    keys=a.datasets or CLS+SEG
    for key in CLS:
        if key not in keys:
            continue
        for seed in SEEDS:
            e=Path("full")/key/f"s{seed}"
            def spec(stage,arm,root,*parts):
                return (key,seed,stage,arm,root,tuple(parts))
            yield spec("core","native",e,*BASE_FILES)
            yield spec("profile","seeds-0-1-2",e/"profiles"/"seeds-0-1-2","profile.json",
                        "manifest.json","fold0.json","fold0.npz","fold1.json","fold1.npz")
            yield spec("mechanism","layers",e/"mechanism","scores.npz","report.json","maps.pt","lock.json")
            for stem in REPEATS+("ten_views","counterfactual"):
                yield spec("review",stem,e/"review",stem+".json",stem+".npz","manifest.json")
            yield spec("review","stages",e/"review","stages.json")
            for stem in SHIFTS:
                yield spec("stress",stem,e/"stress",stem+".json",stem+".npz")
            for arm in ("native",)+STANDARD+EXTENDED:
                files=("report.json","predictions.npz")
                if arm!="native":
                    files+=("locked.json","history.json","best.pt")
                yield spec("controls",arm,e/"controls"/arm,*files)
            if key in SCAN:
                for name in sample_names(key,seed):
                    yield spec("sampling",name,Path("sampling")/key/f"s{seed}"/name,
                               "validation.json","manifest.json")
    for key in SEG:
        if key in keys:
            for seed in SEEDS:
                for arm in DENSE:
                    yield key,seed,"dense",arm,Path("dense")/key/f"seed_{seed}"/arm,(
                        "report.json","config.json","best.pt","history.json","locked.json","splits.npz","predictions.npz")


def atomic_csv(file,rows):
    if not rows:
        return
    tmp=file.with_suffix(".csv.tmp-"+str(os.getpid()))
    with tmp.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp,file)


def status(a,deep=False):
    if deep:
        from review_audit import Inspector
        inspector=Inspector(a)
    rows=[]
    for key,s,stage,arm,rel,parts in expected(a):
        root=a.evidence/rel
        missing=[f for f in parts if not (root/f).is_file() or not (root/f).stat().st_size]
        state="missing" if missing else "present"
        note=" ".join(missing)
        if deep and not missing:
            try:
                inspector.verify(key,s,stage,arm,root,parts)
                state="verified"
            except Exception as exc:
                state="invalid"
                note=f"{type(exc).__name__}: {exc}"
        rows.append(dict(dataset=key,seed=s,stage=stage,arm=arm,state=state,
                         path=rel.as_posix(),detail=note))
    a.reports.mkdir(parents=True,exist_ok=True)
    atomic_csv(a.reports/("audit.csv" if deep else "progress.csv"),rows)
    for k in dict.fromkeys(row["stage"] for row in rows):
        cnt=Counter(r["state"] for r in rows if r["stage"]==k)
        print(f"{k:13s}",dict(cnt))
    bad=[r for r in rows if r["state"] in ("invalid","missing")]
    if deep:
        inspector.save()
    print(f"{len(rows)-len(bad)} / {len(rows)} expected records. Missing or invalid: {len(bad)}.")
    return rows


def elapsed(a):
    logs=sorted((a.reports/"logs").glob("*.jsonl"))
    secs=0.
    for log in logs:
        for line in log.read_text(encoding="utf8").splitlines():
            try:
                record=json.loads(line)
            except json.JSONDecodeError:
                continue
            secs+=record.get("elapsed_seconds",0.)
    print(f"Recorded subprocess hours for this report directory: {secs/3600:.3f}")
    if a.hourly_rate is not None:
        print(f"At {a.hourly_rate:g}/hour: {a.hourly_rate*secs/3600:.2f} for recorded time only.")
    print("Excludes setup, reporting, idle time and interrupted stages without an end event.")


def common(a):
    args=["--data",str(a.data),"--out",str(a.out),"--evidence",str(a.evidence),"--reports",str(a.reports)]
    if a.scan_zip:
        args+=["--scan-zip",str(a.scan_zip)]
    if a.offline:
        args+=["--offline"]
    if a.energy:
        args+=["--energy"]
    return args


def verify_lists():
    from evidence import controls,dense,shifts
    import review_training,review_probes
    if (set(STANDARD)!=set(v for values in controls.FAMILIES.values() for v in values)
          or set(SHIFTS)!={"clean_0",*(f"{k}_{s}" for k,s in shifts.CELLS)}
          or set(DENSE)!=set(dense.DENSE_ARMS) or EXTENDED!=review_training.EXTRA
          or set(REPEATS)!={f"{k}_{n}_{i}" for k,n,i in review_probes.cells()}):
        raise ValueError("Schedule does not match the implemented arms")


def step(a,stage,k,seed):
    """Run an isolated job without exporting all previous reports after every job."""
    import torch
    from evidence import __main__ as launch
    import recover
    verify_lists()
    opts=launch.parser(["plan",*common(a)])
    runtime=recover.environment(opts)
    if stage in ("prepare","holdout","meter") or stage.startswith(("arm.","dense.")):
        from h100_parallel import execute
        execute(opts,runtime,stage,k,seed)
    elif stage=="check" and k in SEG:
        from benchmark_data import prepare,check
        (check if a.offline else prepare)(a.data,[k])
        data=launch.dense.load_dense(a.data/k,k)
        print("Verified dense data",k,data[-1])
    elif stage=="dense":
        launch.dense_jobs(opts,k,[seed])
    elif stage=="sampling":
        launch.sampling(opts,k,seed,runtime)
    elif stage in ("profile","review","extended"):
        import profile_routing
        data,info=launch.prepare_data(opts.data,k,opts.device,None,"shuffled",False,opts.scan_zip)
        if stage=="profile":
            profile_routing.run(opts,k,list(SEEDS),data,info,runtime)
        else:
            rec=profile_routing.inputs(opts,k,[seed],data,info)[0]
            if stage=="review":
                import review_probes
                review_probes.run(rec,data,launch.directory(rec["config"],info),runtime)
            else:
                import review_training
                review_training.run(rec,data)
    else:
        if stage=="critical":
            opts.groups=["routing","dynamics","compute"]
            stage="controls"
        elif stage=="remaining":
            if k in ("m40","objbg"):
                opts.groups=["neighborhood","transfer"]
                # Energy already covers ANN, factor, matched, RT and factor_small.
                opts.energy=False
            stage="controls"
        if stage not in ("check","core","mechanism","controls","stress"):
            raise ValueError(stage)
        launch.classify(opts,k,max(0,seed),stage,runtime)
    torch.cuda.synchronize()


def dispatch(a,jobs):
    logdir=a.reports/"logs"
    logdir.mkdir(parents=True,exist_ok=True)
    tag=dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S")+"-"+str(os.getpid())
    log=logdir/(tag+".jsonl")
    def track(**data):
        with log.open("a",encoding="utf8") as w:
            w.write(json.dumps(dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(),**data))+"\n")
    unavailable=set()
    errors=[]
    for i,(stage,key,seed) in enumerate(jobs,1):
        ident=f"{stage}-{key}-"+(f"s{seed}" if seed>=0 else "all")
        prefix=f"[{i}/{len(jobs)}] {ident}"
        if ((key,seed) in unavailable or (seed<0 and any(d==key for d,s in unavailable))):
            print(prefix,"skipped due to a failed prerequisite",flush=True)
            track(name=ident,status="dependency")
            continue
        print(prefix,flush=True)
        track(name=ident,status="start")
        cmd=[sys.executable,"-u",str(Path(__file__).resolve()),"_step",*common(a),
             "--job",stage,key,str(seed)]
        start=time.monotonic()
        path=logdir/f"{tag}-{ident}.log"
        with path.open("w",encoding="utf8") as sink:
            with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                  text=True,encoding="utf8",errors="replace") as child:
                for line in child.stdout:
                    print(line,end="",flush=True)
                    sink.write(line)
                    sink.flush()
                code=child.wait()
        seconds=time.monotonic()-start
        track(name=ident,status="failed" if code else "ok",elapsed_seconds=seconds,exit_code=code)
        if code:
            errors.append(ident)
            print(prefix,"failed. Read",path,flush=True)
            if stage=="core":
                unavailable.add((key,seed))
            # A killed process or exhausted disk often affects every subsequent job.
            if a.fail_fast or code<0 or shutil.disk_usage(a.reports).free<2*2**30:
                break
        print(prefix,f"elapsed {seconds/3600:.3f} h",flush=True)
    return errors


def main(argv=None):
    a=parse(argv)
    if a.mode=="plan":
        print_plan(a)
        return 0
    if a.mode=="status":
        status(a)
        elapsed(a)
        return 0
    if a.mode=="_step":
        return step(a,a.job[0],a.job[1],int(a.job[2]))
    import recover
    a.reports.mkdir(parents=True,exist_ok=True)
    with recover.exclusive(a.reports/".suite.lock"):
        return coordinate(a)


def coordinate(a):
    verify_lists()
    if a.mode=="audit":
        return int(any(r["state"]!="verified" for r in status(a,deep=True)))
    errors=[]
    if a.mode!="pack":
        import torch
        if not torch.cuda.is_available():
            raise SystemExit("Request one CUDA GPU first. This launcher will not run training without one.")
        print("CUDA",torch.cuda.get_device_name(0),"visible devices",torch.cuda.device_count())
        if a.energy:
            print("Energy requested. Use an exclusive physical GPU and inspect energy_status.csv.")
        a.reports.mkdir(parents=True,exist_ok=True)
        a.out.mkdir(parents=True,exist_ok=True)
        a.evidence.mkdir(parents=True,exist_ok=True)
        for loc in (a.data,a.out,a.evidence,a.reports):
            loc.mkdir(parents=True,exist_ok=True)
            print(loc,"free GiB:",int(shutil.disk_usage(loc).free/2**30))
        jobs=plan(a)
        if a.gpus>1:
            import h100_parallel as parallel
            slots=parallel.devices(a.gpus,torch.cuda,os.environ)
            print("GPU slots:",slots,"logs:",a.reports/"logs",flush=True)
            parallel.describe(a,jobs)
            errors=parallel.dispatch(a,jobs,slots)
        else:
            print("Launching",len(jobs),"stage groups in sequence. Logs:",a.reports/"logs")
            errors=dispatch(a,jobs)
        elapsed(a)
        if errors:
            print("Failed groups:",", ".join(errors))
        if a.mode=="check":
            return int(bool(errors))
    from review_audit import deliver
    rows=status(a,deep=True)
    # A partial run is still useful. All uploaded records are explicit about coverage.
    if any(r["state"]=="verified" and r["stage"] in ("core","dense","sampling") for r in rows):
        deliver(a,rows)
    else:
        print("No verified classification, sampling or segmentation runs to package.")
        return 1
    bad=[r for r in rows if r["state"]!="verified"]
    if a.mode=="first":
        bad=[r for r in bad if r["dataset"]=="objbg" and r["seed"]==0 and r["stage"]=="core"]
    elif a.mode=="main":
        bad=[r for r in bad if r["stage"] in STAGES]
    elif a.mode=="pack":
        bad=[r for r in bad if r["state"]=="invalid"]
    if errors or bad:
        print("Incomplete or invalid evidence. Inspect audit.csv and the stage logs before resuming.")
        return 1
    print("Requested command completed. See audit.csv for scope and remaining rows.")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
