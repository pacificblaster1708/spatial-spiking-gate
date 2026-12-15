"""Position-conditioned spike counts fused into the original, frozen classifier."""
import torch
from backbone import forward

def sketch(pos,bits,part):
    # [B,N,C] mean rates, positions alone, or their interactions.
    h=torch.cat(bits,dim=-1)
    if part=='rate':return h.mean(1)
    x=pos-pos.mean(1,keepdim=True)
    x=x/x.norm(dim=-1,keepdim=True).amax(1,keepdim=True).clamp_min(1.e-6)
    # Tensor-product linear splines: a partition of unity on [-1,1]^3.
    bases=(1-(x.unsqueeze(-1)-x.new_tensor([-1.,0.,1.])).abs()).clamp_min(0)
    a,b,c=bases.unbind(2)
    bins=(a[...,None,None]*b[...,None,:,None]*c[...,None,None,:]).flatten(2)
    if part=='xyz':return bins.mean(1)
    if part=='additive':return torch.cat([bins.mean(1),h.mean(1)],1)
    if part!='joint':raise ValueError(part)
    return torch.bmm(bins.transpose(1,2),h).flatten(1)/pos.size(1)

def balanced_logits(s):
    return s-s.mean(-1,keepdim=True)

def features(net,x,mode,parts,**kw):
    tr={}
    y=forward(net,x,mode,trace=tr,**kw)
    return y,{key:sketch(x,tr['bits'],key) for key in parts}

def apply(logits,feat,params):
    return logits+(feat@params['weight']+params['bias'])*params['gain']

@torch.no_grad()
def fit(h,z,y,t,v):
    """Fit on training rows t and choose strength on v. No test labels accepted or needed."""
    C=z.shape[-1]
    u=h[t].mean(0)
    norm=(h[t]-u).square().sum(1).mean().sqrt().clamp_min(1.e-6)
    x=(h-u)/norm
    target=torch.nn.functional.one_hot(y[t],C).float()
    target-=target.mean(0)
    base=balanced_logits(z[t])
    normlog=base.square().mean().sqrt().clamp_min(1.e-6)
    # Solve smaller primal or dual. Use double for normal equation factorization.
    a=x[t].double()
    rhs=target.double()
    dual=a.shape[0]<a.shape[1]
    gram=a@a.T if dual else a.T@a
    grid=[];best=None
    for lam in (.03,.3,3.):
        g=gram.clone()
        g.diagonal().add_(lam)
        w=(a.T@torch.linalg.solve(g,rhs) if dual else torch.linalg.solve(g,a.T@rhs)).float()
        w=w/norm
        bias=-(u@w)
        scale=normlog/balanced_logits(h[t]@w+bias).square().mean().sqrt().clamp_min(1.e-6)
        w=w*scale;bias=bias*scale
        for gain in (0.,.25,.5,1.,2.,4.):
            p=dict(weight=w,bias=bias,gain=gain,lam=lam)
            pred=apply(z[v],h[v],p)
            ok=int((pred.argmax(1)==y[v]).sum())
            grid.append([lam,gain,ok])
            key=(ok,-gain,-lam)
            if best is None or key>best[0]:best=(key,p)
    return best[1],grid

class Predictor(torch.nn.Module):
    """Bundle an original checkpoint with an optional saved linear correction."""
    def __init__(self,backbone,params,mode='factor'):
        super().__init__()
        self.backbone=backbone
        self.mode=mode
        self.part=params.get('part','joint')
        self.gain=params['gain']
        self.register_buffer('weight',params['weight'])
        self.register_buffer('bias',params['bias'])
    def forward(self,x):
        if not self.gain:return forward(self.backbone,x,self.mode)
        logits,h=features(self.backbone,x,self.mode,[self.part])
        return logits+self.gain*(h[self.part]@self.weight+self.bias)

