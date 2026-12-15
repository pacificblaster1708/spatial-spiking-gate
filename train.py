"""Fit the original network. Select by validation only. Test set is never scored here."""
import argparse, json, time, random
from pathlib import Path
import numpy as np, torch
from backbone import build, training_loss, forward
from data import load, partitions, augment

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--data',required=True)
    a.add_argument('--out',required=True)
    a.add_argument('--start',help='state dict or original best_model.pth, fine-tune only')
    a.add_argument('--seed',type=int,default=0)
    a.add_argument('--classes',type=int,default=10)
    a.add_argument('--points',type=int,default=1024)
    a.add_argument('--k',type=int,default=20)
    a.add_argument('--steps',type=int,default=4)
    a.add_argument('--batch',type=int,default=32)
    a.add_argument('--epochs',type=int,default=300)
    a.add_argument('--lr',type=float,default=.1)
    a.add_argument('--kind',choices=['matched','aptec'],default='aptec')
    a.add_argument('--mode',choices=['factor','native','canonical','spatial'],default='factor')
    a.add_argument('--route',choices=['max','first','uniform','argmax'],default='max')
    a.add_argument('--graph',choices=['dynamic','xyz'],default='dynamic')
    a.add_argument('--alpha',type=float,default=.5)
    a.add_argument('--decay',type=float,default=1.)
    a.add_argument('--consistency',type=float,default=0.)
    a.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a.add_argument('--threads',type=int,default=4)
    a.add_argument('--limit',type=int,default=0,help='training examples per class, pilot only')
    a.add_argument('--optimizer',choices=['sgd','adamw'],default='sgd')
    a.add_argument('--drop',type=float,default=.5)
    opt=a.parse_args()
    if opt.mode=='native' and (opt.consistency or opt.kind!='aptec' or opt.graph!='dynamic' or opt.route!='max' or opt.alpha!=.5 or opt.decay!=1.):a.error('native uses original parameters')
    torch.set_num_threads(opt.threads)
    torch.manual_seed(opt.seed);random.seed(opt.seed);np.random.seed(opt.seed)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    x,y,test=load(opt.data,opt.classes,opt.points)
    train,val,_=partitions(y,test)
    if opt.limit:
        train=torch.cat([train[y[train]==i][:opt.limit] for i in range(opt.classes)])
    out=Path(opt.out);out.mkdir(exist_ok=True,parents=True)
    if (out/'best.pt').exists():raise FileExistsError('Choose a fresh --out directory')
    (out/'config.json').write_text(json.dumps(vars(opt),indent=2))
    net=build(opt.classes,opt.k,opt.steps,opt.drop,opt.start).to(opt.device)
    if opt.optimizer=='sgd':optim=torch.optim.SGD(net.parameters(),lr=opt.lr,momentum=.9,weight_decay=1e-5)
    else:optim=torch.optim.AdamW(net.parameters(),lr=opt.lr,weight_decay=1e-4)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optim,opt.epochs,eta_min=opt.lr*.01)
    best=-1
    print('fit/val',len(train),len(val),vars(opt),flush=True)
    for epoch in range(opt.epochs):
        start=time.perf_counter();net.train();hits=0;total=0
        for i,ids in enumerate(train[torch.randperm(len(train))].split(opt.batch)):
            if len(ids)==1:continue
            z=augment(x[ids].to(opt.device));t=y[ids].to(opt.device)
            optim.zero_grad(set_to_none=True)
            if opt.mode=='native':
                p=net(z)['x'];loss=torch.nn.functional.cross_entropy(p,t,label_smoothing=.2)
            else:
                loss,p=training_loss(net,z,t,opt.kind,opt.consistency,opt.route,opt.alpha,opt.decay,opt.graph,opt.mode)
            if not torch.isfinite(loss):raise ArithmeticError('nonfinite loss')
            loss.backward()
            optim.step()
            hits+=(p[:len(t)].argmax(1)==t).sum().item();total+=len(t)
        schedule.step()
        net.eval()
        with torch.no_grad():
            ps=torch.cat([forward(net,x[ids].to(opt.device),opt.mode,'static',alpha=opt.alpha,decay=opt.decay,graph=opt.graph).cpu() for ids in val.split(opt.batch)])
        score=(ps.argmax(1)==y[val]).sum().item()
        row=dict(epoch=epoch+1,train=hits/total,val=score/len(val),seconds=time.perf_counter()-start)
        print(row,flush=True)
        with (out/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if score>best:
            best=score
            torch.save(dict(model_state_dict=net.state_dict(),epoch=epoch+1,config=vars(opt)),out/'best.pt')
if __name__=='__main__':main()
