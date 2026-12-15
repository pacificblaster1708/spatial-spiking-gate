"""Optional disjoint-block inference. Each point appears once. Blocks share the trained network."""
import argparse,torch,json,numpy as np,time
from pathlib import Path
from data import load,partitions
from backbone import build,forward
from residual import features,apply
from evaluate import score,paired
from diagnostics import counts,synchronize

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--weights',required=True);p.add_argument('--data',required=True)
    p.add_argument('--joint',required=True);p.add_argument('--out',required=True)
    p.add_argument('--block',type=int,default=128);p.add_argument('--blocks',type=int,default=8)
    p.add_argument('--k',type=int,default=20);p.add_argument('--classes',type=int,default=10)
    p.add_argument('--steps',type=int,default=4);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32=False
    n=a.blocks*a.block
    x,y,mask=load(a.data,a.classes,n)
    _,v,e=partitions(y,mask)
    net=build(a.classes,a.k,a.steps,weights=a.weights).to(a.device).eval()
    par=torch.load(a.joint,weights_only=True,map_location=a.device)
    def get(h):
        z,f=features(net,h.reshape(-1,a.block,3),'factor',['joint'])
        q=apply(z,f['joint'],par)
        return torch.stack((z,q),1).reshape(-1,a.blocks,2,a.classes)
    out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
    meta={'config':vars(a),'scores':{},'ops_per_block':counts(a.block,a.k,a.steps,a.classes)}
    # Fixed recipe. No additional fitting, no cherry picking subsets.
    for name,ids in [('val',v),('test',e)]:
        a0=time.perf_counter()
        r=torch.cat([get(x[ix].to(a.device)).cpu() for ix in ids.split(a.batch)])
        bank={}
        for m in sorted(set([1,a.blocks//2,a.blocks])):
            if m<1:continue
            for j,part in enumerate(['base','joint']):
                bank[part+str(m)]=r[:,:m,j,:].mean(1)
        meta['scores'][name]={k:score(z,y[ids]) for k,z in bank.items()}
        meta[name+'_vs_base']=paired(bank['base'+str(a.blocks)],bank['joint'+str(a.blocks)],y[ids])
        meta[name+'_seconds']=time.perf_counter()-a0
        print(name,meta['scores'][name],flush=True)
        np.savez_compressed(out/(name+'.npz'),ids=ids.numpy(),labels=y[ids].numpy(),logits=r.numpy())
    times=[]
    for i in range(-2,20):
        h=x[v[i]][None].to(a.device)
        synchronize(a.device);start=time.perf_counter_ns()
        get(h).mean(1)
        synchronize(a.device)
        if i>=0:times.append((time.perf_counter_ns()-start)/1e6)
    meta['ms']=times
    (out/'partition.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':main()
