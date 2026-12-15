"""Optional NVIDIA experiment. Requires an energy counter and nvidia-ml-py.
No synthetic fallback is substituted when energy telemetry is absent.
"""
import time,torch,argparse,json
from pathlib import Path
from data import load,partitions
from backbone import build,forward
from residual import Predictor

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--weights',required=True);p.add_argument('--data',required=True)
    p.add_argument('--joint');p.add_argument('--out',required=True)
    p.add_argument('--classes',type=int,default=40);p.add_argument('--points',type=int,default=1024)
    p.add_argument('--batch',type=int,default=8);p.add_argument('--steps',type=int,default=4)
    p.add_argument('--repeats',type=int,default=5);p.add_argument('--passes',type=int,default=5)
    a=p.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required. No energy measurement performed.')
    import pynvml as nv
    nv.nvmlInit()
    try:
        device='cuda:0'
        # Resolve by UUID to honor CUDA_VISIBLE_DEVICES. Require a physical GPU counter.
        props=torch.cuda.get_device_properties(0)
        uuid=str(props.uuid)
        gpu=nv.nvmlDeviceGetHandleByUUID(uuid if uuid.startswith('GPU-') else 'GPU-'+uuid)
        counter=lambda:nv.nvmlDeviceGetTotalEnergyConsumption(gpu)
        counter()
        torch.backends.cudnn.allow_tf32=False
        x,y,test=load(a.data,a.classes,a.points)
        _,val,_=partitions(y,test)
        samples=[x[i].to(device) for i in val.split(a.batch)]
        net=build(a.classes,steps=a.steps,weights=a.weights).eval().to(device)
        calls={'native':lambda z:forward(net,z,'native'),
               'factor_plus_recurrence':lambda z:forward(net,z,'factor','aptec'),
               'factor':lambda z:forward(net,z,'factor'),
               'certified':lambda z:forward(net,z,'certified')}
        if a.joint:
            params=torch.load(a.joint,map_location='cpu',weights_only=True)
            calls['joint']=Predictor(net,params).eval().to(device)
        for call in calls.values():
            for _ in range(8):call(samples[0])
        torch.cuda.synchronize()
        report=dict(configuration=vars(a),gpu=props.name,torch=str(torch.__version__),runs=[])
        keys=list(calls)
        for i in range(a.repeats):
            for k in keys[i%len(keys):]+keys[:i%len(keys)]:
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                before=counter();t=time.perf_counter()
                for _ in range(a.passes):
                    for z in samples:calls[k](z)
                torch.cuda.synchronize()
                duration=time.perf_counter()-t;delta=counter()-before
                if delta<=0:raise RuntimeError('Energy counter did not advance. No validated measurement.')
                n=a.passes*len(val)
                row=dict(arm=k,run=i,objects=n,seconds=duration,mJ_per_object=delta/n,
                         objects_per_second=n/duration,peak_allocated_bytes=torch.cuda.max_memory_allocated())
                report['runs'].append(row)
                print(row,flush=True)
        Path(a.out).write_text(json.dumps(report,indent=2))
    finally:nv.nvmlShutdown()
if __name__=='__main__':main()
