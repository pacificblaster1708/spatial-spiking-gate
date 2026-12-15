"""Batch-one timing for the exploratory grouped predictor with matched calibration."""
from pathlib import Path
import json,time,torch,numpy as np,argparse
from data import load,partitions
from backbone import build,forward
from residual import features,apply

@torch.inference_mode()
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--data',required=True)
    a.add_argument('--weights',required=True)
    a.add_argument('--correction',required=True)
    a.add_argument('--out',required=True)
    a=a.parse_args()
    torch.set_num_threads(4)
    net=build(weights=a.weights).eval()
    par=torch.load(a.correction,map_location='cpu',weights_only=True)
    x,y,mask=load(a.data,10,1024)
    _,v,_=partitions(y,mask)
    def run(x,mode):
        if mode=='native_1024':return forward(net,x,'native')
        blocks=x.reshape(8,128,3)
        if mode=='base_blocks':return forward(net,blocks,'factor').mean(0,keepdim=True)
        if mode=='native_blocks':return forward(net,blocks,'native').mean(0,keepdim=True)
        z,h=features(net,blocks,'factor',['joint'])
        return apply(z.mean(0,keepdim=True),h['joint'].mean(0,keepdim=True),par)
    modes=['native_1024','native_blocks','base_blocks','refit_blocks']
    times={k:[] for k in modes};changes=0
    for i in range(-2,20):
        pos=x[v[i]][None]
        pred={}
        for k in modes[i%4:]+modes[:i%4]:
            start=time.perf_counter_ns()
            z=run(pos,k)
            elapsed=(time.perf_counter_ns()-start)/1e6
            if i>=0:times[k].append(elapsed)
            pred[k]=int(z.argmax())
        if i>=0:changes+=int(pred['base_blocks']!=pred['native_blocks'])
    q={k:np.percentile(row,[50,95]).tolist() for k,row in times.items()}
    print('median, p95',q,'changed base predictions',changes,flush=True)
    Path(a.out).write_text(json.dumps(dict(ms=times,summary=q,ids=v[:20].tolist(),changed=changes),indent=2))
if __name__=='__main__':main()
