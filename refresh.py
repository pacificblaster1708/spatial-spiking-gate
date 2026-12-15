"""Exploratory density adaptation using unlabeled training objects only."""
import argparse,torch,json
from pathlib import Path
from backbone import forward,build
from data import load,partitions

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True);p.add_argument('--weights',required=True)
    p.add_argument('--out',required=True);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--classes',type=int,default=10);p.add_argument('--points',type=int,default=1024)
    p.add_argument('--batch',type=int,default=8);p.add_argument('--batches',type=int,default=32)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args()
    torch.set_num_threads(a.threads);torch.manual_seed(134)
    torch.backends.cudnn.allow_tf32=False
    net=build(a.classes,weights=a.weights).to(a.device).train()
    for m in net.modules():
        if isinstance(m,torch.nn.modules.batchnorm._BatchNorm):
            m.reset_running_stats()
            m.momentum=None
        if isinstance(m,torch.nn.Dropout):m.eval()
    x,y,mask=load(a.data,a.classes,a.points)
    t,_,_=partitions(y,mask)
    ids=t[torch.randperm(len(t))[:a.batches*a.batch]]
    for j,ix in enumerate(ids.split(a.batch)):
        forward(net,x[ix].to(a.device),'factor','matched')
        if j%8==0:print('BN batches',j+1,flush=True)
    root=Path(a.out);root.mkdir(exist_ok=True,parents=True)
    (root/'refresh.json').write_text(json.dumps(dict(config=vars(a),ids=ids.tolist()),indent=2))
    torch.save(dict(model_state_dict=net.eval().state_dict()),root/'refreshed.pt')
if __name__=='__main__':main()
