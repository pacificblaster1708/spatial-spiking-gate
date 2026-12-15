"""Predict on normalized XYZ saved as a NumPy array. Same preprocessing as mesh.py."""
import argparse,json
import numpy as np
import torch
from backbone import build,forward
from residual import Predictor,features,apply
LABELS='bathtub bed chair desk dresser monitor night_stand sofa table toilet'.split()

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('array',help='[N,3] or [B,N,3] .npy, centered and radius-normalized per object')
    p.add_argument('--weights',default='results/pilot/best.pt')
    p.add_argument('--correction',default='results/eval/joint.pt',help='matching correction or none')
    p.add_argument('--mode',choices=['factor','native','median','spatial','union','certified','quotient','canonical'],default='factor')
    p.add_argument('--blocks',type=int,default=1,help='use 8 with 1024-point pilot inputs')
    p.add_argument('--classes',type=int,default=10)
    p.add_argument('--steps',type=int,default=4);p.add_argument('--k',type=int,default=20)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args();torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=False
    arr=np.load(a.array,allow_pickle=False)
    if arr.ndim==2:arr=arr[None]
    if arr.ndim!=3 or arr.shape[2]!=3 or not np.isfinite(arr).all():p.error('Expected finite XYZ rows')
    if a.blocks<1 or arr.shape[1]%a.blocks or arr.shape[1]<a.blocks*a.k:p.error('Invalid partition size')
    if a.weights!='results/pilot/best.pt' and a.correction=='results/eval/joint.pt':
        p.error('Set --correction none or provide a matching calibration file for custom weights')
    net=build(a.classes,a.k,a.steps,weights=a.weights).eval().to(a.device)
    if a.correction!='none':
        if a.mode!='factor':p.error('The supplied residual was fitted on factor features. Select --correction none for other modes.')
        head=torch.load(a.correction,map_location='cpu',weights_only=True)
        model=Predictor(net,head).to(a.device).eval()
    else:model=lambda x:forward(net,x,a.mode)
    for row in arr:
        x=torch.tensor(row,dtype=torch.float32,device=a.device).reshape(a.blocks,-1,3)
        if a.correction!='none' and a.blocks>1:
            scores,fields=features(net,x,'factor',[head['part']])
            z=apply(scores.mean(0),fields[head['part']].mean(0),head).cpu()
        else:
            z=model(x).mean(0).cpu()
        i=int(z.argmax())
        print(json.dumps({'class_id':i,'label':LABELS[i] if a.classes==10 else i,'logits':z.tolist()}))
if __name__=='__main__':main()
