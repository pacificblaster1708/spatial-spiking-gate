"""Single-device launch. Example: python run.py --suite core --data data/mn10.npz --out runs/m10"""
import argparse, gc, hashlib, json, platform, sys
from pathlib import Path
import numpy as np
import torch
from experiment import train, save, recipe, SUITES, ARMS
from data import load,partitions
from measure import evaluate
from summarize import summarize

def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def get_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',choices=SUITES,default='core')
    p.add_argument('--arms',nargs='+',choices=ARMS,help='override suite membership')
    p.add_argument('--data',type=Path,help='prepared NPZ')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--classes',type=int,default=10,choices=[10,40,15])
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    p.add_argument('--points',type=int,default=1024)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--eval-batch',type=int,default=8)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--epochs',type=int,default=300)
    p.add_argument('--lr',type=float,default=.1)
    p.add_argument('--trials',type=int,default=30)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--fast',action='store_true',help='omit slow native boundary/compaction probes')
    p.add_argument('--stop-after',type=int,help='stop after this many complete jobs in this invocation')
    a=p.parse_args()
    if a.suite in ['preflight','smoke']:
        a.epochs=1
        a.seeds=[0]
        if a.suite=='smoke':
            a.classes,a.points,a.batch,a.eval_batch=3,160,4,3
    elif not a.dry_run and (not a.data or a.data.suffix!='.npz'):p.error('--data must point to a prepared NPZ')
    if min(a.threads,a.eval_batch,a.epochs,a.trials,a.lr)<=0 or a.batch<2:p.error('invalid numeric option')
    if len(set(a.seeds))!=len(a.seeds):p.error('seeds must be unique')
    return a

def dataset(a):
    if a.suite in ['preflight','smoke']:
        m=6 if a.suite=='smoke' else max(6,2*a.batch//a.classes+4)
        y=torch.arange(a.classes).repeat_interleave(m)
        mask=torch.arange(len(y))%m>=m-2
        x=torch.randn(len(y),a.points,3,generator=torch.Generator().manual_seed(17))
        ident='synthetic-'+a.suite
    else:
        x,y,mask=load(a.data,a.classes,a.points)
        ident=digest(a.data)
    if x.shape!=(len(y),a.points,3) or y.ndim!=1 or mask.shape!=y.shape or not torch.isfinite(x).all():
        raise ValueError('Bad shapes or nonfinite coordinates')
    t,v,e=partitions(y,mask)
    if a.suite=='preflight':
        # Each arm gets its full requested batch for its memory check.
        v=t[:a.batch]
        t=t[a.batch:]
        if len(t)<a.batch:raise ValueError('preflight needs more examples')
    elif not all(len(y[ix].unique())==a.classes for ix in (t,v,e)):
        raise ValueError('Missing classes in a split')
    if len(torch.cat([t,v,e]).unique())!=len(t)+len(v)+len(e):raise AssertionError('split overlap')
    return (x,y,t,v,e),ident

def main():
    a=get_args()
    arms=a.arms or SUITES[a.suite]
    if len(arms)!=len(set(arms)):raise ValueError('Duplicate arm')
    jobs=[(s,name,recipe(name,a)) for s in a.seeds for name in arms]
    print(len(jobs),'jobs,',a.epochs,'epochs per job,',len(jobs)*a.epochs,'total epochs')
    if a.dry_run:
        for s,name,c in jobs:print(s,name,c)
        return
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. Check the PyTorch build and driver or use --device cpu for smoke.')
    torch.set_num_threads(a.threads)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    data,sha=dataset(a)
    x,y,t,v,e=data
    root=a.out
    root.mkdir(exist_ok=True,parents=True)
    src=Path(__file__).resolve().parent
    code={f.relative_to(src).as_posix():digest(f) for f in sorted([src/p for p in ['run.py','experiment.py','measure.py','backbone.py','residual.py','data.py','evaluate.py','boundary.py']]+list((src/'models').glob('*.py')))}
    info=dict(dataset_sha256=sha,classes=a.classes,points=a.points,split_seed=112,train=len(t),val=len(v),test=len(e),
            purpose=a.suite if a.suite in ['smoke','preflight'] else 'research',source=code)
    mf=root/'manifest.json'
    if mf.exists() and json.loads(mf.read_text())!=info:raise ValueError('Data, code or experiment changed. Choose a new --out.')
    save(mf,info)
    np.savez(root/'splits.npz',train=t.numpy(),val=v.numpy(),test=e.numpy())
    machine=dict(torch=str(torch.__version__),cuda=torch.version.cuda,python=sys.version,numpy=np.__version__,os=platform.platform())
    if a.device=='cuda':
        props=torch.cuda.get_device_properties(0)
        machine.update(gpu=props.name,memory=props.total_memory,capability=[props.major,props.minor],cudnn=torch.backends.cudnn.version())
    print(machine,info['dataset_sha256'],len(t),len(v),len(e),flush=True)
    done=0
    for i,(s,name,c) in enumerate(jobs):
        folder=root/('seed_'+str(s))/name
        folder.mkdir(parents=True,exist_ok=True)
        meta=dict(name=name,seed=s,recipe=c,epochs=a.epochs,lr=a.lr,device=a.device,
                  data=sha,classes=a.classes,eval_batch=a.eval_batch,fast=a.fast,trials=a.trials,threads=a.threads)
        cfg=folder/'config.json'
        if cfg.exists() and json.loads(cfg.read_text())!=meta:raise ValueError('Changed options at '+str(folder)+'. Use a fresh --out.')
        save(cfg,meta)
        print('[%d/%d]'%(i+1,len(jobs)),folder,flush=True)
        if (folder/'report.json').is_file():
            print('Completed, skipping.')
            continue
        save(folder/'machine.json',machine)
        try:
            net,result=train(folder,c,meta,data,a,s)
            if a.suite!='preflight':
                result.update(evaluate(net,c,name,folder,data,a))
            save(folder/'report.json',dict(**meta,**result))
            del net
        except torch.cuda.OutOfMemoryError as err:
            raise RuntimeError('CUDA OOM in '+name+'. Repeat preflight with --batch 16 --eval-batch 4 in a NEW directory and keep matched controls at the same batch.') from err
        gc.collect()
        if a.device=='cuda':torch.cuda.empty_cache()
        done+=1
        summarize(root)
        if a.stop_after and done>=a.stop_after:break
    summarize(root)
    print('Finished. See',root,flush=True)
if __name__=='__main__':main()

