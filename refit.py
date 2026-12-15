"""Exploratory resolution-matched calibration. One linear map, averaged training features."""
import argparse,time,torch,json,numpy as np
from pathlib import Path
from backbone import build
from residual import features,fit,apply
from data import load,partitions
from evaluate import score,paired

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True);p.add_argument('--weights',required=True)
    p.add_argument('--out',required=True);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--batch',type=int,default=4);p.add_argument('--blocks',type=int,default=8)
    p.add_argument('--block',type=int,default=128);p.add_argument('--classes',type=int,default=10)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args();torch.set_num_threads(a.threads)
    torch.set_float32_matmul_precision('highest');torch.backends.cudnn.allow_tf32=False
    net=build(a.classes,weights=a.weights).eval().to(a.device)
    root=Path(a.out);root.mkdir(exist_ok=True,parents=True)
    x,y,mask=load(a.data,a.classes,a.block*a.blocks)
    t,v,e=partitions(y,mask)
    def extract(ids):
        zs=[];hs=[]
        for j,ix in enumerate(ids.split(a.batch)):
            h=x[ix].to(a.device).view(-1,a.block,3)
            logits,f=features(net,h,'factor',['joint'])
            zs.append(logits.view(len(ix),a.blocks,-1).mean(1).cpu())
            hs.append(f['joint'].view(len(ix),a.blocks,-1).mean(1).cpu())
            if j%125==0:print('calibration rows',j*a.batch,'of',len(ids),flush=True)
        return torch.cat(zs),torch.cat(hs)
    tv=torch.cat([t,v])
    z,h=extract(tv)
    params,grid=fit(h,z,y[tv],torch.arange(len(t)),torch.arange(len(t),len(tv)))
    info={'config':vars(a),'grid':grid,'gain':params['gain'],'lambda':params['lam'],
          'validation':score(apply(z[len(t):],h[len(t):],params),y[v])}
    (root/'locked.json').write_text(json.dumps(info,indent=2))
    torch.save(dict(**params,part='joint'),root/'joint.pt')
    print('locked',info['validation'],params['lam'],params['gain'],flush=True)
    del h,z
    base,h=extract(e)
    pred=apply(base,h,params)
    info['test']=score(pred,y[e]);info['paired']=paired(base,pred,y[e])
    np.savez_compressed(root/'scores.npz',base=base.numpy(),refit=pred.numpy(),labels=y[e].numpy(),ids=e.numpy())
    (root/'report.json').write_text(json.dumps(info,indent=2))
    print('test',info['test'],info['paired'])
if __name__=='__main__':main()
