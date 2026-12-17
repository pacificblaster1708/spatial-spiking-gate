"""Prespecified training interventions. All use training-only fitting and the same holdout."""
from pathlib import Path
import math
import random
import time
import torch
from torch import nn
from torch.nn import functional as F

from backbone import gate, cutoff, edge_values, mpr
from data import augment
from experiment import recipe, model, save, read, infer, loss_fn, sync
from .stats import metrics, save_npz, load_json
from .probes import timing

FAMILIES = {
    "routing": ("t1","first","uniform","argmax"),
    "dynamics": ("factor","matched","fixed","fixed125","fixed150","leak","t1","t2","t6","fixed_t1","matched_t1","aligned1"),
    "neighborhood": ("factor","k10","k40","partial","xyz","spatial"),
    "compute": ("ann","factor","factor_small","rt"),
    "transfer": ("point_max","point_first","point_uniform","point_argmax"),
}


class PointPool(nn.Module):
    """Pointwise MLP with global maximum. No graph construction or feature transform."""
    def __init__(self, classes, route):
        super().__init__()
        self.route=route
        self.body=nn.Sequential(nn.Conv1d(3,64,1,bias=False),nn.BatchNorm1d(64),nn.ReLU(),
                                nn.Conv1d(64,128,1,bias=False),nn.BatchNorm1d(128),nn.ReLU(),
                                nn.Conv1d(128,512,1,bias=False),nn.BatchNorm1d(512))
        self.head=nn.Sequential(nn.Linear(512,256),nn.BatchNorm1d(256),nn.ReLU(),
                                nn.Dropout(.5),nn.Linear(256,classes))

    def forward(self,x):
        e=self.body(x.transpose(1,2))
        kind="aptec" if self.training else "static"
        if self.route=="max":
            y=gate(e.max(2).values,1,kind)
        else:
            s=gate(e,1,kind)
            if self.route=="first":
                y=s.max(2).values
            elif self.route=="uniform":
                y=s.amax(2)
            elif self.route=="argmax":
                y=s.gather(2,e.argmax(2,keepdim=True)).squeeze(2)
            else:
                raise ValueError(self.route)
        return self.head(y)


def components(arm,a):
    if arm.startswith("point_"):
        return PointPool(a.classes,arm[6:]),{"mode":"point","route":arm[6:],"batch":a.batch,"steps":1}
    if arm=="aligned1":
        # Keep the graph cutoff and its clipped training surrogate equal to
        # the matched four-step graph. Only the readout runs for one step.
        c=recipe("matched_t1",a)
        th=cutoff(4)
        c.update(alpha=0.,base=1.+math.tanh(3*(th-.5))/math.tanh(1.5)-1.e-6)
        if abs(cutoff(1,0.,1.,c["base"])-th)>1.e-12:
            raise ArithmeticError("Graph cutoff failed to align")
    else:
        c=recipe(arm,a)
    return model(c,a.classes),c


def arm_forward(net,x,c):
    return net(x) if c["mode"]=="point" else infer(net,x,c)


def arm_loss(net,x,y,c):
    if c["mode"]=="point":
        return F.cross_entropy(net(x),y,label_smoothing=.2)
    return loss_fn(net,x,y,c)[0]


@torch.inference_mode()
def evaluate(net,x,y,indices,a,c):
    net.eval()
    z=torch.cat([arm_forward(net,x[i].to(a.device),c).cpu() for i in indices.split(a.eval_batch)])
    if not torch.isfinite(z).all():
        raise ArithmeticError("Nonfinite control logits")
    return z,int((z.argmax(1)==y[indices]).sum())


def run_control(arm,data,a,dest,manifest):
    """Checkpoint SGD after complete epochs, preserving optimizer and RNG on restart."""
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/"report.json").is_file():
        if load_json(dest/"report.json")["manifest"]!=manifest:
            raise ValueError("Control run changed")
        return
    x,y,tr,va,te=data
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    net,c=components(arm,a)
    net.to(a.device)
    opt=torch.optim.SGD(net.parameters(),lr=.1,momentum=.9,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=.001)
    history=[]
    winner=None
    last=dest/"last.pt"
    if last.is_file():
        state=read(last)
        if state["manifest"]!=manifest or state["config"]!=c:
            raise ValueError("Control run changes input, settings or source")
        net.load_state_dict(state["weights"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        torch.set_rng_state(state["cpu"])
        if a.device=="cuda":
            torch.cuda.set_rng_state(state["gpu"])
        history=state["history"]
        winner=state["winner"]
        del state
    for epoch in range(len(history),a.epochs):
        net.train()
        sync(a.device)
        if a.device=="cuda":
            torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        total=used=0
        for ix in tr[torch.randperm(len(tr))].split(c["batch"]):
            if len(ix)==1:  # Match the single-replica BN convention in experiment.train.
                continue
            opt.zero_grad(set_to_none=True)
            loss=arm_loss(net,augment(x[ix].to(a.device)),y[ix].to(a.device),c)
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite training loss")
            loss.backward()
            opt.step()
            total+=float(loss.detach())*len(ix)
            used+=len(ix)
        sync(a.device)
        elapsed=time.perf_counter()-start
        peak=torch.cuda.max_memory_allocated() if a.device=="cuda" else None
        sched.step()
        _,correct=evaluate(net,x,y,va,a,c)
        history.append(dict(epoch=epoch+1,train_seconds=elapsed,used=used,
                            peak_bytes=peak,loss=total/used,val_correct=correct))
        if winner is None or correct>winner["hits"]:
            winner=dict(hits=correct,epoch=epoch+1,state={k:v.detach().cpu().clone()
                        for k,v in net.state_dict().items()})
        save(last,dict(manifest=manifest,config=c,weights=net.state_dict(),opt=opt.state_dict(),
                       sched=sched.state_dict(),history=history,winner=winner,cpu=torch.get_rng_state(),
                       gpu=torch.cuda.get_rng_state() if a.device=="cuda" else None))
        save(dest/"history.json",history)
        print(arm,history[-1],flush=True)
    net.load_state_dict(winner["state"])
    net.eval()
    save(dest/"best.pt",winner)
    lock=dict(epoch=winner["epoch"],validation_correct=winner["hits"],config=c)
    save(dest/"locked.json",lock)
    times=timing({arm:lambda samples:arm_forward(net,samples,c)},x[va].to(a.device),a)
    z,_=evaluate(net,x,y,te,a,c)
    save_npz(dest/"predictions.npz",ids=te.numpy(),labels=y[te].numpy(),logits=z.numpy())
    save(dest/"report.json",dict(arm=arm,protocol="holdout",manifest=manifest,**lock,
         scores=metrics(z.numpy(),y[te].numpy()),training_s=sum(r["train_seconds"] for r in history),
         peak_bytes=max((r["peak_bytes"] or 0) for r in history) or None,timing=times))


@torch.inference_mode()
def dynamics(net, x, a, limit=32):
    """Measure actual first spikes, reset trajectories and route ambiguity on validation."""
    results=[]
    for i in range(4):
        results.append(dict(layer=i+1,neurons=0,first=[0]*5,mean_pre_reset=[0.]*4,
                            crossings=[0]*4,static_mismatch=0,t1_multiple=0,t1_active=0,
                            first_not_argmax=0))
    for pos in x[:limit].split(a.eval_batch):
        h=pos.to(a.device)
        for i,rec in enumerate(results):
            idx=net.model.knn(h.transpose(1,2),net.model.k)
            p,q=edge_values(h,idx,getattr(net.model,f"conv{i+1}"),False)
            z=p.max(2).values+q
            active=p+q.unsqueeze(2)>cutoff(1)
            cnt=active.sum(2)
            rec["t1_active"]+=int((cnt>0).sum())
            rec["t1_multiple"]+=int((cnt>1).sum())
            rec["first_not_argmax"]+=int(((cnt>0)&(active.float().argmax(2)!=p.argmax(2))).sum())
            mem=torch.zeros_like(z)
            first=torch.zeros_like(z,dtype=torch.long)
            for t in range(4):
                mem=mem+z
                rec["mean_pre_reset"][t]+=float(mem.double().sum())
                spk=mpr(mem)/(1.+.5*z.sigmoid()+1.e-6)>.5
                rec["crossings"][t]+=int(spk.sum())
                first.masked_fill_(spk&(first==0),t+1)
                mem=mem-spk.float()
            for t in range(5):
                rec["first"][t]+=int((first==t).sum())
            rec["neurons"]+=first.numel()
            rec["static_mismatch"]+=int(((first>0)!=(z>cutoff(4))).sum())
            h=(z>cutoff(4)).float()
    for row in results:
        row["mean_pre_reset"]=[v/row["neurons"] for v in row["mean_pre_reset"]]
    return dict(validation_objects=min(len(x),limit),layers=results,threshold=cutoff(4))


def energy_comparison(arms, folder, selection, data, a):
    """Compare completed holdout controls with the holdout native model."""
    from .probes import energy
    from backbone import build
    x,_,_,va,_=data
    controls=[arm for arm in ("ann","factor","matched","rt","factor_small") if arm in arms]
    if not controls:
        return
    out=folder/("energy_"+"_".join(controls)+".json")
    if out.exists() and load_json(out)["status"]=="measured":
        return
    base=build(a.classes,weights=selection).eval().to(a.device)
    methods={"native":lambda p:base(p)["x"]}
    for arm in controls:
        net,c=components(arm,a)
        net.load_state_dict(read(folder/arm/"best.pt")["state"])
        net.to(a.device).eval()
        methods[arm]=lambda v,net=net,c=c:arm_forward(net,v,c)
    result=energy(methods,x[va].to(a.device),a)
    result["methods"]=list(methods)
    save(out,result)
