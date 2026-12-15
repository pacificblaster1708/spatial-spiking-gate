"""One locked evaluation per training recipe. No test data enter calibration."""
import time, json
import numpy as np
import torch
from backbone import forward
from residual import features,apply,fit
from evaluate import score,paired
from experiment import save, infer, sync

@torch.inference_mode()
def evaluate(net,c,name,root,data,a):
    x,y,t,v,e=data
    device=a.device
    short=a.suite=='smoke'
    b=min(a.eval_batch,c['batch'])
    advanced=name in ['native','factor','matched','blocks','spatial','consistency']
    modes=['base']
    if name=='native':
        modes+=['factor','recurrence']
        if not a.fast:modes+=['spatial','median','union','canonical','quotient','certified']
    if name=='blocks':modes+=['group4','group8','direct']
    parts=['xyz','rate','additive','joint'] if advanced else []
    mode='spatial' if name=='spatial' else 'factor'
    params={}
    def input_view(h,groups):
        return h[:,:groups*c['points']].reshape(-1,c['points'],3)
    def batch(h,key):
        if key=='base':return infer(net,h[:,:c['points']],c)
        if key=='direct':return forward(net,h)
        if key.startswith('group'):
            g=int(key[5:])
            return forward(net,input_view(h,g)).reshape(len(h),g,-1).mean(1)
        if key=='recurrence':return forward(net,h,'factor','aptec')
        if key in parts or key in ['transfer','refit']:
            part=key if key in parts else 'joint'
            g=c['groups'] if key in ['transfer','refit'] else 1
            z,f=features(net,input_view(h,g),mode,[part])
            pred=apply(z,f[part],params['joint' if key=='transfer' else key])
            return pred.reshape(len(h),g,-1).mean(1)
        return forward(net,h,key)
    def logits(ids,key):
        z=torch.cat([batch(x[i].to(device),key).cpu() for i in ids.split(b)])
        if not torch.isfinite(z).all():raise ArithmeticError(key)
        return z
    def collect(ids,g,keys):
        zs=[]
        hs={key:[] for key in keys}
        for i in ids.split(b):
            z,f=features(net,input_view(x[i].to(device),g),mode,keys)
            zs.append(z.reshape(len(i),g,-1).mean(1).cpu())
            for key in keys:hs[key].append(f[key].reshape(len(i),g,-1).mean(1).cpu())
        return torch.cat(zs),{k:torch.cat(s) for k,s in hs.items()}
    val={}
    grids={}
    def record(key,z):
        val[key]=score(z,y[v])
        print('validation',key,val[key]['oa'],flush=True)
    for key in modes:record(key,logits(v,key))
    if advanced:
        tv=torch.cat([t,v])
        for g,keys in [(1,parts)]+([(8,['joint'])] if name=='blocks' else []):
            z,h=collect(tv,g,keys)
            for key in keys:
                tag=key if g==1 else 'refit'
                w,grid=fit(h[key],z,y[tv],torch.arange(len(t)),torch.arange(len(t),len(tv)))
                record(tag,apply(z[len(t):],h[key][len(t):],w))
                val[tag].update(gain=w['gain'],lam=w['lam'])
                grids[tag]=grid
                save(root/(tag+'.pt'),dict(**w,part=key,groups=g,mode=mode))
                params[tag]={k:(s.to(device) if torch.is_tensor(s) else s) for k,s in w.items()}
                modes.append(tag)
            del h,z
        if name=='blocks':
            modes.append('transfer')
            record('transfer',logits(v,'transfer'))
    winner=max(val,key=lambda k:val[k]['correct'])
    save(root/'locked.json',dict(choice=winner,validation=val,grid=grids))
    scores={key:logits(e,key) for key in modes}
    np.savez_compressed(root/'scores.npz',labels=y[e].numpy(),ids=e.numpy(),**{k:z.numpy() for k,z in scores.items()})
    metrics={}
    for key,z in scores.items():
        reference='group8' if key in ['transfer','refit'] else 'base'
        metrics[key]=dict(**score(z,y[e]),validation_oa=val[key]['oa'],reference=reference,
                          **paired(scores[reference],z,y[e]))
    # Time the complete forward pass on resident validation inputs, batch 1 and throughput batch.
    timing=[]
    for size in sorted({1,min(b,len(v))}):
        arr=x[v].to(device)
        trials=2 if short else a.trials
        for key in modes:
            for _ in range(1 if short else 5):batch(arr[:size],key)
            sync(device)
            if device=='cuda':torch.cuda.reset_peak_memory_stats()
            samples=[]
            for i in range(trials):
                lo=(i*size)%(len(v)-size+1)
                h=arr[lo:lo+size]
                sync(device)
                tic=time.perf_counter()
                batch(h,key)
                sync(device)
                samples.append(1e3*(time.perf_counter()-tic))
            timing.append(dict(arm=key,batch=size,median_ms=float(np.median(samples)),p95_ms=float(np.quantile(samples,.95)),
               objects_s=1000*size/float(np.mean(samples)),samples_ms=samples,
               peak_allocated_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None))
    return dict(choice=winner,test=metrics,timing=timing)

