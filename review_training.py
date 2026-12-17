"""Additional holdout experiments. Reuse the frozen train/validation split.

The local grouping module tests one isolated max operation on a second
architecture. It is not a reproduction of a published PointNet++ score.
"""
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

import recover
from backbone import gate
from benchmark_data import fingerprint
from data import augment
from experiment import read, save, sync
from evidence import controls, probes
from evidence.stats import save_npz, load_json, metrics

GROUPED=("group_max","group_first","group_uniform","group_argmax")
EXTRA=("consistency","matched_t2")+GROUPED


def reducing_gate(current, route, training):
    """All four routes have identical bits for identical pre-activations."""
    kind="aptec" if training else "static"
    if route=="max":
        return gate(current.max(-1).values,1,kind)
    spikes=gate(current,1,kind)
    if route=="first":
        return spikes.max(-1).values
    if route=="uniform":
        return spikes.amax(-1)
    if route=="argmax":
        return spikes.gather(-1,current.argmax(-1,keepdim=True)).squeeze(-1)
    raise ValueError(route)


class GroupPool(nn.Module):
    """Local relative coordinates, shared MLP, grouped max, global MLP."""
    def __init__(self,classes,route):
        super().__init__()
        self.route=route
        self.local=nn.Sequential(nn.Conv2d(3,64,1,bias=False),nn.BatchNorm2d(64),nn.ReLU(),
                    nn.Conv2d(64,128,1,bias=False),nn.BatchNorm2d(128))
        self.mix=nn.Sequential(nn.Conv1d(131,256,1,bias=False),nn.BatchNorm1d(256),nn.ReLU(),
                    nn.Conv1d(256,512,1,bias=False),nn.BatchNorm1d(512),nn.ReLU())
        self.head=nn.Sequential(nn.Linear(512,256),nn.BatchNorm1d(256),nn.ReLU(),
                                 nn.Dropout(.5),nn.Linear(256,classes))

    def forward(self,pos):
        # First 128 rows after the common per-object permutation. Coordinates
        # and the neighbors are identical across the four gradient routes.
        centers=pos[:,:128]
        idx=torch.cdist(centers,pos).topk(min(pos.size(1),32),largest=False).indices
        rows=pos[torch.arange(len(pos),device=pos.device)[:,None,None],idx]
        local=self.local((rows-centers[:,:,None]).permute(0,3,1,2).contiguous())
        y=reducing_gate(local,self.route,self.training)
        return self.head(self.mix(torch.cat([centers.transpose(1,2),y],1)).amax(2))


def train_group(arm,data,a,dest,manifest):
    """Holdout fit, independent checkpoint and validation lock for each route."""
    dest.mkdir(parents=True,exist_ok=True)
    key=dest/"report.json"
    if key.exists():
        if load_json(key)["manifest"]!=manifest or not (dest/"predictions.npz").is_file():
            raise ValueError("Changed or incomplete grouped result in "+str(dest))
        return
    x,y,tr,va,te=data
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    cfg=dict(mode="point",route=arm.removeprefix("group_"),centers=128,k=32,batch=a.batch,steps=1)
    net=GroupPool(a.classes,cfg["route"]).to(a.device)
    opt=torch.optim.SGD(net.parameters(),lr=.1,momentum=.9,weight_decay=1.e-5)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=.001)
    history,winner=[],None
    last=dest/"last.pt"
    if last.is_file():
        r=read(last)
        if r["manifest"]!=manifest or r["config"]!=cfg:
            raise ValueError("Grouped run changed")
        net.load_state_dict(r["weights"])
        opt.load_state_dict(r["opt"])
        schedule.load_state_dict(r["schedule"])
        torch.set_rng_state(r["cpu"])
        if a.device=="cuda":
            torch.cuda.set_rng_state(r["cuda"])
        history,winner=r["history"],r["winner"]
        del r
    for epoch in range(len(history),a.epochs):
        net.train()
        sync(a.device)
        if a.device=="cuda":
            torch.cuda.reset_peak_memory_stats()
        t0=time.perf_counter()
        total=used=0
        for ids in tr[torch.randperm(len(tr))].split(a.batch):
            if len(ids)<2:
                continue
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(net(augment(x[ids].to(a.device))),y[ids].to(a.device),label_smoothing=.2)
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite grouped loss")
            loss.backward()
            opt.step()
            total+=float(loss.detach())*len(ids)
            used+=len(ids)
        sync(a.device)
        elapsed=time.perf_counter()-t0
        peak=torch.cuda.max_memory_allocated() if a.device=="cuda" else None
        schedule.step()
        _,hits=controls.evaluate(net,x,y,va,a,cfg)
        history.append(dict(epoch=epoch+1,loss=total/used,used=used,train_seconds=elapsed,
                            val_correct=hits,peak_bytes=peak))
        if winner is None or hits>winner["hits"]:
            winner=dict(epoch=epoch+1,hits=hits,
                        state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
        save(last,dict(manifest=manifest,config=cfg,history=history,winner=winner,weights=net.state_dict(),
             schedule=schedule.state_dict(),opt=opt.state_dict(),cpu=torch.get_rng_state(),
             cuda=torch.cuda.get_rng_state() if a.device=="cuda" else None))
        save(dest/"history.json",history)
        print(arm,history[-1],flush=True)
    net.load_state_dict(winner["state"])
    net.eval()
    save(dest/"best.pt",winner)
    lock=dict(epoch=winner["epoch"],validation_correct=winner["hits"],config=cfg)
    save(dest/"locked.json",lock)
    wall=probes.timing({arm:net},x[va].to(a.device),a)
    logits,_=controls.evaluate(net,x,y,te,a,cfg)
    save_npz(dest/"predictions.npz",ids=te.numpy(),labels=y[te].numpy(),logits=logits.numpy())
    save(key,dict(arm=arm,protocol="holdout",manifest=manifest,**lock,training_s=sum(
         r["train_seconds"] for r in history),scores=metrics(logits.numpy(),y[te].numpy()),
         timing=wall,peak_bytes=max(r["peak_bytes"] or 0 for r in history) or None))


def run(record,data,arms=EXTRA):
    root=record["directory"]
    conf=dict(load_json(root/"manifest.json"),extended_code=fingerprint(Path(__file__)))
    with recover.exclusive(root/".running"):
        for arm in arms:
            if arm not in EXTRA:
                raise ValueError(arm)
            method=train_group if arm in GROUPED else controls.run_control
            method(arm,data,record["config"],root/"controls"/arm,conf)
