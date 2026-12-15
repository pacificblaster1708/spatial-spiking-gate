"""Matched spatial controls. Run after run.py with the same prepared cache."""
import argparse,json
from pathlib import Path
import torch,numpy as np
from backbone import forward
from experiment import model,read,save
from data import load,partitions
from residual import sketch,fit,apply
from evaluate import paired,score
from run import digest

@torch.inference_mode()
def control(folder,x,y,t,v,e,device,batch):
    meta=json.loads((folder/'report.json').read_text())
    cfg=meta['recipe']
    net=model(cfg,meta['classes']).eval().to(device)
    net.load_state_dict(read(folder/'best.pt')['model_state_dict'])
    cache=[]
    ann=meta['name']=='ann'
    def capture(layer,args,result):
        cache.append(result.max(-1).values.transpose(1,2))
    if ann:
        for j in range(1,5):getattr(net,'conv%dleakeyRelu'%j).register_forward_hook(capture)
    def extract(ids,shuffle):
        logits=[];rows=[]
        for ix in ids.split(batch):
            pos=x[ix].to(device)
            if ann:
                cache.clear()
                z=net(pos)['x']
                bits=cache
            else:
                tr={}
                z=forward(net,pos,'factor',trace=tr)
                bits=tr['bits']
            assert [h.shape[-1] for h in bits]==[64,64,128,256]
            if shuffle:
                # A stable, label-free within-object permutation preserves both marginals.
                perm=torch.stack([torch.randperm(pos.size(1),generator=torch.Generator().manual_seed(341+int(i))) for i in ix]).to(device)
                pos=pos.gather(1,perm.unsqueeze(-1).expand_as(pos))
            logits.append(z.cpu())
            rows.append(sketch(pos,bits,'joint').cpu())
        return torch.cat(logits),torch.cat(rows)
    root=folder/'spatial_controls'
    root.mkdir(exist_ok=True)
    tv=torch.cat([t,v])
    params={}
    validation={}
    for tag in ['aligned','shuffled']:
        z,h=extract(tv,tag=='shuffled')
        w,grid=fit(h,z,y[tv],torch.arange(len(t)),torch.arange(len(t),len(tv)))
        params[tag]=w
        validation[tag]=dict(grid=grid,lam=w['lam'],gain=w['gain'],score=score(apply(z[len(t):],h[len(t):],w),y[v]))
        save(root/(tag+'.pt'),dict(**w,part='joint'))
        del h,z
    save(root/'locked.json',validation)
    scores={}
    for key,w in params.items():
        z,h=extract(e,key=='shuffled')
        scores['base']=z
        scores[key]=apply(z,h,w)
    np.savez_compressed(root/'scores.npz',labels=y[e].numpy(),ids=e.numpy(),**{k:j.numpy() for k,j in scores.items()})
    result=dict(test={k:score(j,y[e]) for k,j in scores.items()},
                aligned_vs_shuffled=paired(scores['shuffled'],scores['aligned'],y[e]),
                aligned_vs_base=paired(scores['base'],scores['aligned'],y[e]))
    save(root/'report.json',result)
    print(folder,result,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--arms',nargs='+',default=['native','ann'],choices=['ann','native','matched','factor'])
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    manifest=json.loads((a.root/'manifest.json').read_text())
    if digest(a.data)!=manifest['dataset_sha256']:raise ValueError('Dataset mismatch')
    x,y,mask=load(a.data,manifest['classes'],manifest['points'])
    t,v,e=partitions(y,mask)
    found=0
    for arm in a.arms:
        for f in sorted(a.root.glob('seed_*/'+arm+'/report.json')):
            found+=1
            if not (f.parent/'spatial_controls/report.json').exists():
                control(f.parent,x,y,t,v,e,a.device,a.batch)
    if not found:raise ValueError('Train at least one requested arm first.')
if __name__=='__main__':main()

