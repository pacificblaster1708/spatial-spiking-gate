"""Run any locked run.py classifier on pre-normalized single objects or batches."""
import argparse,json
from pathlib import Path
import torch,numpy as np
from backbone import forward
from experiment import model,read,infer
from residual import features,apply

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path,help='A training folder such as runs/m10/seed_0/native')
    p.add_argument('xyz',type=Path,help='Normalized XYZ .npy, shape N x 3 or B x N x 3')
    p.add_argument('--arm',default='locked',help='A report.json test key, or locked')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args()
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    r=json.loads((a.run/'report.json').read_text())
    arm=r['choice'] if a.arm=='locked' else a.arm
    if arm not in r['test']:p.error('Select one of '+', '.join(r['test']))
    c=r['recipe']
    net=model(c,r['classes']).to(a.device).eval()
    net.load_state_dict(read(a.run/'best.pt')['model_state_dict'])
    headfile=a.run/(('joint' if arm=='transfer' else arm)+'.pt')
    head=read(headfile) if arm in ['joint','rate','xyz','additive','transfer','refit'] else None
    if head:
        head={k:w.to(a.device) if torch.is_tensor(w) else w for k,w in head.items()}
    x=np.load(a.xyz,allow_pickle=False)
    if x.ndim==2:x=x[None]
    if x.ndim!=3 or x.shape[-1]!=3 or not np.isfinite(x).all():p.error('Expected finite XYZ input')
    groups={'group4':4,'group8':8,'refit':8,'transfer':8}.get(arm,1)
    n=c['points']*(c['groups'] if arm=='direct' else groups)
    if x.shape[1]!=n:p.error('Expected exactly %d points per object for %s'%(n,arm))
    for pos in x:
        z=torch.as_tensor(pos,dtype=torch.float32,device=a.device).reshape(groups,-1,3)
        if head:
            base,h=features(net,z,head['mode'],[head['part']])
            pred=apply(base,h[head['part']],head)
        elif arm=='base':pred=infer(net,z,c)
        elif arm in ['direct','group4','group8']:pred=forward(net,z)
        elif arm=='recurrence':pred=forward(net,z,'factor','aptec')
        else:pred=forward(net,z,arm)
        logits=pred.mean(0)
        print(json.dumps(dict(arm=arm,class_id=int(logits.argmax()),logits=logits.cpu().tolist())))
if __name__=='__main__':main()

