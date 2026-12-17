"""Run whole independent study jobs on one host. The parent alone writes reports."""
from collections import Counter
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import h100_suite as suite

METER_ARMS=("ann","factor","matched","rt","factor_small")
# Give long-running fits a chance to start early within each priority level.
SIZE={"pb":6,"m40":5,"s3dis":4,"part":3,"m10":2,"objonly":1,"objbg":1}


def devices(n, cuda, environ):
    """Use only the first n already visible devices, including Slurm masks and UUIDs."""
    count=cuda.device_count()
    if not 1<=n<=count:
        raise SystemExit(f"Requested {n} GPUs but only {count} are visible. No jobs started.")
    mask=environ.get("CUDA_VISIBLE_DEVICES")
    slots=[str(i) for i in range(count)] if mask is None else [s.strip() for s in mask.split(",")]
    chosen=slots[:n]
    if len(chosen)!=n or len(set(chosen))!=n or any(not s or s=="-1" for s in chosen):
        raise SystemExit("Invalid or duplicate CUDA_VISIBLE_DEVICES. No jobs started.")
    # The audit requires matched hardware for timing and cross-seed comparisons.
    names=[cuda.get_device_name(i) for i in range(n)]
    if len(set(names))!=1:
        raise SystemExit(f"Choose matching GPU models for this study. Found {names}.")
    return chosen


def graph(jobs,energy):
    """Map a unique (stage, setting, seed) to the stages it must wait for."""
    deps={}
    def add(job,*needs):
        if job in deps:
            raise ValueError(f"Duplicate job {job}")
        deps[job]=frozenset(needs)
    for stage,k,s in jobs:
        key=(stage,k,s)
        core=("core",k,s)
        prep=("prepare",k,-1)
        if stage=="check":
            add(key)
        elif stage=="core":
            deps.setdefault(prep,frozenset())
            add(key,prep)
        elif stage=="profile":
            add(key,*(("core",k,seed) for seed in suite.SEEDS))
        elif stage=="dense":
            deps.setdefault(prep,frozenset())
            for arm in suite.DENSE:
                add(("dense."+arm,k,s),prep)
        elif stage=="critical":
            # These arms are a prioritized subset of STANDARD. Enqueue them once below.
            continue
        elif stage=="remaining":
            ref=("holdout",k,s)
            add(ref,core)
            for arm in suite.STANDARD:
                add(("arm."+arm,k,s),ref)
            if energy:
                add(("meter",k,s),*(("arm."+arm,k,s) for arm in METER_ARMS))
        elif stage=="extended":
            for arm in suite.EXTENDED:
                add(("arm."+arm,k,s),("holdout",k,s))
        else:
            add(key,core)
    if any(not needs.issubset(deps) for needs in deps.values()):
        raise ValueError("Incomplete dependency graph")
    return deps


def resource(job):
    stage,k,s=job
    if stage in ("prepare","check") and k in ("m10","m40"):
        return ("shared-modelnet-archive",)
    if stage in ("core","stress","mechanism","sampling","holdout"):
        return ("training-directory",k,s)
    return job


def priority(job):
    stage,k,s=job
    phase=stage.split(".")[0]
    order={"check":0,"prepare":0,"core":1,"profile":2,"mechanism":3,"review":4,
           "stress":5,"holdout":6,"meter":7,"sampling":8,"dense":9,"arm":10}
    rank=order[phase]
    if stage.startswith("arm.") and k in ("m40","objbg"):
        if stage[4:] in suite.STANDARD[:15]+("ann","factor_small","rt"):
            rank=7
    # Keep OBJ-BG as the first accuracy check, then start the larger workloads.
    if phase in ("core","prepare") and k=="objbg":
        return rank,-10,s
    return rank,-SIZE[k],s


def describe(a,jobs):
    queue=graph(jobs,a.energy)
    counts=Counter(k.split(".")[0] for k,_,_ in queue)
    print(f"Parallel plan: up to {a.gpus} GPUs on one host, one process per GPU.")
    print(f"{len(queue)} jobs including data preparation and evaluation:",dict(counts))
    print("One owner per output directory. A single audit and ZIP follow all workers.")


def execute(opts,runtime,stage,k,s):
    """Extra steps called in isolated subprocesses with exactly one visible GPU."""
    import recover
    from benchmark_data import prepare,check,fingerprint
    from evidence import __main__ as launch
    from evidence import controls
    from evidence.stats import load_json
    from profile_routing import inputs
    import review_training
    if stage=="prepare":
        if k in suite.SEG:
            (check if opts.offline else prepare)(opts.data,[k])
        else:
            launch.prepare_data(opts.data,k,opts.device,None,"shuffled",not opts.offline,
                                opts.scan_zip if k in suite.SCAN else None)
        return
    if stage.startswith("dense."):
        arm=stage.split(".",1)[1]
        if arm not in suite.DENSE:
            raise ValueError(arm)
        opts.dense_arms=[arm]
        launch.dense_jobs(opts,k,[s])
        return
    if stage=="holdout":
        # Native reference only. No arm can overwrite its seed's shared state.
        opts.groups=[]
        opts.energy=False
        launch.classify(opts,k,s,"controls",runtime)
        return
    data,info=launch.prepare_data(opts.data,k,opts.device,None,"shuffled",False,
                                  opts.scan_zip if k in suite.SCAN else None)
    rec=inputs(opts,k,[s],data,info)[0]
    cfg=rec["config"]
    root=rec["directory"]
    conf=load_json(root/"manifest.json")
    if conf["gpu"]!=runtime.get("gpu"):
        raise ValueError("Control hardware differs from the frozen run")
    target=root/"controls"
    if stage=="meter":
        ckpt=launch.directory(cfg,info)/"selection"/"best.pt"
        with recover.exclusive(target/".meter.running"):
            controls.energy_comparison(METER_ARMS,target,ckpt,data,cfg)
        return
    if not stage.startswith("arm."):
        raise ValueError(stage)
    arm=stage[4:]
    if arm not in suite.STANDARD+suite.EXTENDED:
        raise ValueError(arm)
    if arm in suite.EXTENDED:
        conf=dict(conf,extended_code=fingerprint(Path(review_training.__file__)))
    dest=target/arm
    dest.mkdir(exist_ok=True,parents=True)
    train=review_training.train_group if arm in review_training.GROUPED else controls.run_control
    with recover.exclusive(dest/".running"):
        train(arm,data,cfg,dest,conf)


def command(a,job):
    stage,k,s=job
    args=suite.common(a)
    # First writer prepares all mutable data. Workers only consume cached inputs.
    if stage not in ("prepare","check") and "--offline" not in args:
        args.append("--offline")
    return [sys.executable,"-u",str(Path(suite.__file__).resolve()),"_step",
            *args,"--job",stage,k,str(s)]


def label(job):
    stage,k,s=job
    return f"{stage}-{k}-"+(f"s{s}" if s>=0 else "all")


def stop_children(running):
    for p,_,_ in running.values():
        if p.poll() is None:
            p.terminate()
    for p,_,_ in running.values():
        try:
            p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def dispatch(a,jobs,slots):
    """A work queue with dataset/seed dependencies and no concurrent report writers."""
    deps=graph(jobs,a.energy)
    waiting=sorted(deps,key=priority)
    ok,failed=set(),set()
    running={}
    errors=[]
    logdir=a.reports/"logs"
    logdir.mkdir(parents=True,exist_ok=True)
    tag=dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S")+"-"+str(os.getpid())
    def track(job,status,**extra):
        stamp=dt.datetime.now(dt.timezone.utc).isoformat()
        row=dict(utc=stamp,name=label(job),status=status,**extra)
        with (logdir/(tag+".jsonl")).open("a",encoding="utf8") as f:
            f.write(json.dumps(row)+"\n")
    def on_stop(signum,frame):
        raise KeyboardInterrupt
    previous=signal.signal(signal.SIGTERM,on_stop)
    try:
        while waiting or running:
            for slot,(proc,job,start) in list(running.items()):
                code=proc.poll()
                if code is None:
                    continue
                seconds=time.monotonic()-start
                del running[slot]
                state="failed" if code else "ok"
                track(job,state,slot=slot,exit_code=code,elapsed_seconds=seconds)
                print(f"GPU {slot} {state} {label(job)} ({seconds/3600:.3f} h)",flush=True)
                if code:
                    failed.add(job)
                    errors.append(label(job))
                    print("See",logdir/f"{tag}-{label(job)}.log",flush=True)
                    if a.fail_fast or code<0 or shutil.disk_usage(a.reports).free<2*2**30:
                        return errors
                else:
                    ok.add(job)
            # Propagate failures only to jobs that require the failed records.
            while True:
                blocked=[j for j in waiting if deps[j]&failed]
                if not blocked:
                    break
                for job in blocked:
                    waiting.remove(job)
                    failed.add(job)
                    track(job,"dependency")
            busy={resource(job) for _,job,_ in running.values()}
            for slot in slots:
                if slot in running:
                    continue
                job=next((j for j in waiting if deps[j]<=ok and resource(j) not in busy),None)
                if job is None:
                    break
                waiting.remove(job)
                busy.add(resource(job))
                path=logdir/f"{tag}-{label(job)}.log"
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=slot)
                start=time.monotonic()
                with path.open("w",encoding="utf8") as out:
                    proc=subprocess.Popen(command(a,job),env=env,stdout=out,stderr=subprocess.STDOUT)
                running[slot]=(proc,job,start)
                track(job,"start",slot=slot)
                print(f"[{len(deps)-len(waiting)}/{len(deps)}] GPU {slot} {label(job)} -> {path}",flush=True)
            if waiting and not running:
                raise RuntimeError("No runnable jobs. Check study dependencies.")
            if running:
                time.sleep(.25)
    finally:
        signal.signal(signal.SIGTERM,previous)
        stop_children(running)
    return errors
