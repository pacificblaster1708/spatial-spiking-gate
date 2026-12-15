"""Validation-only model selection and paired evaluation of a frozen backbone."""
import argparse,json,time,platform
from pathlib import Path
import torch,numpy as np
from backbone import build,forward
from data import load,partitions
from residual import features,apply,fit

def score(z,y):
    pred=z.argmax(1)
    return dict(correct=int((pred==y).sum()),n=len(y),oa=100*float((pred==y).double().mean()),
                macro=100*float(torch.stack([(pred[y==i]==i).double().mean() for i in y.unique()]).mean()))

def paired(a,b,y):
    rng=np.random.default_rng(43)
    ok1=a.argmax(1)==y;ok2=b.argmax(1)==y
    d=ok2.int().numpy()-ok1.int().numpy()
    est=np.concatenate([d[rng.integers(len(y),size=(250,len(y)))].mean(1) for _ in range(40)])
    return dict(changed=int((a.argmax(1)!=b.argmax(1)).sum()),fixed=int((~ok1&ok2).sum()),
                harmed=int((ok1&~ok2).sum()),pp=100*d.mean(),ci95=(100*np.quantile(est,[.025,.975])).tolist())

def get_args():
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True);p.add_argument('--weights',required=True)
    p.add_argument('--out',required=True);p.add_argument('--classes',type=int,default=10)
    p.add_argument('--points',type=int,default=1024);p.add_argument('--k',type=int,default=20)
    p.add_argument('--steps',type=int,default=4);p.add_argument('--batch',type=int,default=16)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--modes',nargs='+',default=['factor','spatial','median','union','canonical','quotient'])
    p.add_argument('--parts',nargs='+',default=['xyz','rate','joint'])
    p.add_argument('--quick',action='store_true',help='tiny pipeline check, never for reporting')
    p.add_argument('--reference',action='store_true',help='also evaluate the original implementation')
    p.add_argument('--seed',type=int,default=112,help='partition seed (must match training)')
    return p.parse_args()

@torch.inference_mode()
def main():
    a=get_args()
    assert 'factor' in a.modes
    torch.set_num_threads(a.threads)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    net=build(a.classes,a.k,a.steps,weights=a.weights).to(a.device).eval()
    out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
    x,y,mask=load(a.data,a.classes,a.points)
    t,v,e=partitions(y,mask,a.seed)
    if a.quick:t,v,e=t[:40],v[::15],e[::30]
    def extract(ids,mode,parts=()):
        zz=[];hs={p:[] for p in parts}
        for i in ids.split(a.batch):
            pos=x[i].to(a.device)
            if parts:
                z,h=features(net,pos,mode,parts)
                for p in parts:hs[p].append(h[p].cpu())
            else:z=forward(net,pos,mode)
            zz.append(z.cpu())
        return torch.cat(zz),{p:torch.cat(rows) for p,rows in hs.items()}
    result={'settings':vars(a),'validation':{},'grid':{},'test':{},'paired':{}}
    def emit(key,val):
        result[key]=val
        (out/'report.json').write_text(json.dumps(result,indent=2))
        print(key,val,flush=True)
    emit('split_sizes',[len(t),len(v),len(e)])
    # Restrict selection to validation. Correction always uses the factored graph.
    for mode in a.modes:
        z,_=extract(v,mode)
        result['validation'][mode]=score(z,y[v])
        print('val',mode,result['validation'][mode],flush=True)
    z,h=extract(torch.cat([t,v]),'factor',a.parts)
    print('extracted training and validation features',flush=True)
    params={}
    for p in a.parts:
        w,grid=fit(h[p],z,y[torch.cat([t,v])],torch.arange(len(t)),torch.arange(len(t),len(z)))
        params[p]=w
        sc=score(apply(z[len(t):],h[p][len(t):],w),y[v])
        sc.update(gain=w['gain'],lam=w['lam'])
        result['validation'][p]=sc
        result['grid'][p]=grid
        torch.save(dict(**w,part=p),out/(p+'.pt'))
        print('val',p,sc,flush=True)
    winner=max(result['validation'],key=lambda k:result['validation'][k]['correct'])
    emit('validation_choice',winner)
    # Commit to a choice before processing test inputs.
    (out/'locked.json').write_text(json.dumps({'choice':winner,'validation':result['validation']},indent=2))
    del h
    test={}
    test['factor'],ht=extract(e,'factor',a.parts)
    for p in a.parts:test[p]=apply(test['factor'],ht[p],params[p])
    for mode in a.modes+(['native'] if a.reference else []):
        if mode!='factor':test[mode]=extract(e,mode)[0]
        print('computed',mode,flush=True)
    ref=test.get('native',test['factor'])
    for name,z in test.items():
        result['test'][name]=score(z,y[e])
        result['paired'][name]=paired(ref,z,y[e])
    np.savez_compressed(out/'scores.npz',labels=y[e].numpy(),ids=e.numpy(),**{k:v.numpy() for k,v in test.items()})
    emit('test',result['test']);emit('paired',result['paired'])
if __name__=='__main__':main()
