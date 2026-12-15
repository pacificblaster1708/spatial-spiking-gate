"""Decisions over the entire kth-distance boundary. No sampled tie permutations."""
import math
from functools import lru_cache
import torch
from backbone import project

def spatial_order(x):
    order=torch.stack([h.unique(dim=0,sorted=True,return_inverse=True)[1].argsort() for h in x])
    h=x.gather(1,order[...,None].expand_as(x))
    u=h.square().sum(2)
    d=(u[:,:,None]+u[:,None,:]-2*h@h.transpose(1,2)).clamp_min(0)
    return h,order.argsort(1),.25*d/d.amax((1,2),keepdim=True).clamp_min(1.e-8)

def canonical_knn(x,k):
    # Lexicographic ordering, integer Hamming distances in binary blocks.
    out=[]
    for h in x:
        _,ids=h.unique(dim=0,sorted=True,return_inverse=True)
        order=ids.argsort(stable=True)
        f=h[order]
        d=f.square().sum(1)
        dist=d[:,None]+d[None,:]-2*(f@f.T)
        idx=order[dist.argsort(dim=1,stable=True)[:,:k]]
        out.append(idx[order.argsort()])
    return torch.stack(out)

@lru_cache(None)
def rank_for(b,r):
    """Smallest number of positive witnesses giving P(hit)>=1/2."""
    assert 1<=r<=b
    lo,hi=1,b-r+1
    denom=math.comb(b,r)
    while lo<hi:
        mid=(lo+hi)//2
        if 2*math.comb(b-mid,r)<=denom:hi=mid
        else:lo=mid+1
    return lo

def single(h,layer,k,mode,stats=None):
    # Binary features only. Reduce centers but retain original candidate multiplicity.
    unique,ix=h.unique(dim=0,sorted=True,return_inverse=True)
    n=h.shape[0]
    dots=unique@h.T
    disk=unique.sum(1)[:,None]+h.sum(1)[None,:]-2*dots
    vals,idx=(-disk).topk(k,dim=1)
    p,q=project(unique,layer)
    bn=layer[1].bn3
    scale=bn.weight*torch.rsqrt(bn.running_var+bn.eps)
    p=p*scale
    q=(q-bn.running_mean)*scale+bn.bias
    base=p[ix[idx]].amax(1)
    if stats is not None or mode!='quotient':
        rad=-vals[:,-1:]
        b=(disk==rad).sum(1)
        r=k-(disk<rad).sum(1)
        ambiguous=b>r
        if stats is not None:
            stats.setdefault('rows',[]).append([n,len(unique),int(ambiguous[ix].sum()),int(b[ix].sum())])
        if mode!='quotient':
            # Group by rank to avoid per-center kernel launches. Pack boundary
            # neighbors into rows. Larger shells are processed in bounded chunks.
            ranks=torch.tensor([rank_for(bi,ri) if mode=='median' else 1 for bi,ri in zip(b.tolist(),r.tolist())],device=h.device)
            for rank in ranks[ambiguous].unique().tolist():
                rows=torch.where(ambiguous&(ranks==rank))[0]
                for a in rows.split(32):
                    d=disk[a]
                    mask=d==rad[a]
                    width=int(b[a].max())
                    # All matching rows appear before padding, irrespective of tie order.
                    valid,cols=mask.to(torch.int32).topk(width,1)
                    shell=p[ix[cols]].masked_fill(~valid.bool().unsqueeze(-1),-torch.inf)
                    order=shell.amax(1) if rank==1 else shell.topk(rank,dim=1).values[:,rank-1]
                    core=p[ix[idx[a]]].masked_fill((vals[a]==-rad[a]).unsqueeze(-1),-torch.inf).amax(1)
                    base[a]=torch.maximum(core,order)
    return (base+q)[ix]

def aggregate(x,layer,k,mode,trace):
    return torch.stack([single(h,layer,k,mode,trace) for h in x])

