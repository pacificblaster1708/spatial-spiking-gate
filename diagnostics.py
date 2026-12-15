"""Paired probes, operation counts, and latency on a frozen original backbone."""
import platform,time,json,argparse,sys,os
from pathlib import Path
import numpy as np
import torch
from backbone import build,forward
from data import load,partitions
from residual import Predictor

def counts(n,k=20,steps=4,classes=10):
    p=2*n*(3*64+64*64+64*128+128*256)
    shared={'knn_dots':n*n*(3+64+64+128),'conv5':n*512*1024,'head':steps*(2048*512+512*256+256*classes)}
    return dict(shared=shared,native_edge=k*p,factor_edge=p,
                max_comparisons=n*(k-1)*512,graph_neuron_steps=n*512*steps,
                graph_static_thresholds=n*512,head_neuron_steps=steps*(2048+512+256),
                joint_pool=n*27*512,joint_affine=27*512*classes,
                native_edge_input_bytes=4*n*k*2*(3+64+64+128),
                native_edge_output_bytes=4*n*k*512,
                factor_neighbor_values_bytes=4*n*k*512,distance_matrix_bytes=4*n*n)

def synchronize(device):
    if device.startswith('cuda'):torch.cuda.synchronize()

@torch.inference_mode()
def run():
    p=argparse.ArgumentParser()
    p.add_argument('--weights',required=True);p.add_argument('--data',required=True)
    p.add_argument('--out',required=True);p.add_argument('--points',type=int,default=1024)
    p.add_argument('--k',type=int,default=20);p.add_argument('--classes',type=int,default=10)
    p.add_argument('--steps',type=int,default=4);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--samples',type=int,default=48);p.add_argument('--trials',type=int,default=24)
    p.add_argument('--joint');p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(101)
    model=build(a.classes,a.k,a.steps,weights=a.weights).to(a.device).eval()
    if a.joint:joint=Predictor(model,torch.load(a.joint,map_location='cpu',weights_only=True)).to(a.device).eval()
    x,y,mask=load(a.data,a.classes,a.points)
    _,v,_=partitions(y,mask)
    ids=v[torch.randperm(len(v))[:a.samples]]
    stats={'config':vars(a),'machine':[platform.platform(),os.getenv('PROCESSOR_IDENTIFIER'),torch.__version__],
           'ops':counts(a.points,a.k,a.steps,a.classes),'ids':ids.tolist()}
    R=[];P=[]
    names=['native','factor','quotient','median','spatial','certified']
    if a.joint:names+=['joint']
    def get(h,mode,tr=None):
        if mode=='joint':return joint(h)
        return forward(model,h,mode,trace=tr)
    disagreement={k:0 for k in names}
    flips={k:0 for k in ['factor','median','spatial','canonical','union']}
    bitdiff={k:np.zeros(4) for k in flips}
    for ix in ids.split(4):
        h=x[ix].to(a.device);perm=torch.randperm(a.points,device=h.device);undo=perm.argsort()
        base=get(h,'native')
        for mode in set(names+list(flips)):
            tr={};z=get(h,mode,tr)
            if mode in names:disagreement[mode]+=int((z.argmax(1)!=base.argmax(1)).sum())
            if mode=='quotient':R.append(np.asarray(tr['rows']).reshape(3,len(ix),4).sum(1))
            if mode=='certified':P.append(np.asarray(tr['reads']))
            if mode in flips:
                changed={};zz=get(h[:,perm],mode,changed)
                flips[mode]+=int((z.argmax(1)!=zz.argmax(1)).sum())
                for j,(b,c) in enumerate(zip(tr['bits'],changed['bits'])):
                    bitdiff[mode][j]+=float((b!=c[:,undo]).float().mean())*len(ix)
    stats.update(shell=np.sum(R,0).tolist(),probes=np.sum(P,0).tolist(),prediction_change_vs_native=disagreement,
                 permutation_flips=flips,permutation_hamming={k:(b/len(ids)).tolist() for k,b in bitdiff.items()})
    print('structural results',stats,flush=True)
    times={k:[] for k in names};peaks={}
    for i in range(-2,a.trials):
        h=x[ids[i%len(ids)]][None].to(a.device)
        for mode in names[i%len(names):]+names[:i%len(names)]:
            synchronize(a.device)
            if a.device.startswith('cuda'):torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter_ns()
            get(h,mode)
            synchronize(a.device)
            if i>=0:times[mode].append((time.perf_counter_ns()-start)/1e6)
            if a.device.startswith('cuda'):peaks[mode]=max(peaks.get(mode,0),torch.cuda.max_memory_allocated())
    stats.update(ms=times,cuda_peak_bytes=peaks,quantiles_ms={k:np.percentile(t,[50,95]).tolist() for k,t in times.items()})
    print(stats['quantiles_ms'],flush=True)
    Path(a.out).write_text(json.dumps(stats,indent=2))
if __name__=='__main__':run()
