"""Pay for the additional spatial head only on rows with small *base* margins."""
import numpy as np
import torch

from backbone import forward
from experiment import save
from recovery_model import fast_head, features, to_device
from residual import apply
from .probes import timing
from .stats import save_npz, metrics


def margins(z):
    two=z.topk(2,dim=1).values
    return two[:,0]-two[:,1]


def decompose(z, updated):
    """Return the class-centered radial scale and the orthogonal increment."""
    zc=z-z.mean(1,keepdim=True)
    d=updated-z
    dc=d-d.mean(1,keepdim=True)
    denom=zc.square().sum(1,keepdim=True)
    coeff=(zc*dc).sum(1,keepdim=True)/denom.clamp_min(1.e-30)
    return coeff,dc-coeff*zc


@torch.inference_mode()
def predict(net, pos, params, threshold):
    h=forward(net,pos,return_graph=True)
    base=fast_head(net,h)[0]
    if not params["gain"]:
        return base
    if threshold is None:
        return apply(base,features(pos,h,None,["joint"])["joint"],params)
    # Dynamic indexing can synchronize CUDA. Measure wall time including this cost.
    ids=torch.where(margins(base)<=threshold)[0]
    if not ids.numel():
        return base
    X=features(pos.index_select(0,ids),h.index_select(0,ids),None,["joint"])["joint"]
    update=apply(base.index_select(0,ids),X,params)
    return base.index_copy(0,ids,update)


@torch.inference_mode()
def run(net,data,a,folder,lock,maps):
    if (folder/"route.json").is_file():
        return
    x,y,tr,va,te=data
    with np.load(folder/"scores.npz",allow_pickle=False) as f:
        base=torch.from_numpy(f["fast"])
        selected=torch.from_numpy(f["regularized"])
        fixed=torch.from_numpy(f["joint"])
    widths=margins(base).numpy()
    rows=[]
    logits={"fast":base.numpy()}
    for key,corrected in [("regularized",selected),("fixed",fixed)]:
        params=maps[key]
        coeff,perp=decompose(base,corrected)
        logits[key+"_perp"]=(base+perp).numpy()
        logits[key+"_radial"]=(base+coeff*(base-base.mean(1,keepdim=True))).numpy()
        changes=(corrected.argmax(1)==y[te]).int().numpy()-(base.argmax(1)==y[te]).int().numpy()
        good=changes>0
        bad=changes<0
        for q,tau in [(0,None),*((int(k),v) for k,v in lock["margin_thresholds"].items()),(100,None)]:
            keep=np.full(len(te),q==100) if tau is None else widths<=tau
            if not params["gain"]:
                keep[:]=False
            pred=np.where(keep[:,None],corrected.numpy(),base.numpy())
            logits[f"{key}_{q}"]=pred
            # Exact expectation under a uniformly drawn subset of this size.
            frac=float(keep.mean())
            rows.append(dict(method=key,target_pct=q,threshold=tau,used=int(keep.sum()),
                 realized_pct=100*frac,fixed=int(good[keep].sum()),harmed=int(bad[keep].sum()),
                 expected_random_pp=100*float(changes.mean())*frac,
                 delta_pp=100*float(changes[keep].sum())/len(te),**metrics(pred,y[te].numpy())))
    tau=lock["margin_thresholds"]["20"]
    p=to_device(maps["fixed"],a.device)
    actual=torch.cat([predict(net,x[ids].to(a.device),p,tau).cpu() for ids in te.split(a.eval_batch)])
    if not np.array_equal(actual.argmax(1).numpy(),logits["fixed_20"].argmax(1)):
        raise ArithmeticError("Dynamic routing changed top-1 versus applying the locked mask")
    save_npz(folder/"route.npz",ids=te.numpy(),labels=y[te].numpy(),base_margin=widths,**logits)
    # Time a fixed active map so disabled heads cannot masquerade as sparse execution.
    def raw(pos):
        return fast_head(net,forward(net,pos,return_graph=True))[0]
    wall=timing({"fast":raw,"always":lambda b:predict(net,b,p,None),
                 "budget20":lambda b:predict(net,b,p,tau)},x[va].to(a.device),a)
    save(folder/"route.json",dict(rows=rows,thresholds=lock["margin_thresholds"],
          calibration="selection validation base margin",timing=wall,
          execution_check="fixed 20% target vs masked top-1, all test rows"))
