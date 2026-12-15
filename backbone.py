"""Original Spiking DGCNN parameters and readout, with alternative graph execution."""
import math, functools
import torch
import torch.nn.functional as F
from types import SimpleNamespace
from models.dgcnn_cls import dgcnn_spiking
from models.spike_model import SpikeModel_dgcnn

def build(classes=10,k=20,steps=4,drop=.5,weights=None):
    opts=SimpleNamespace(k=k,output_channels=classes,dp_rate=drop)
    net=SpikeModel_dgcnn(dgcnn_spiking(opts),steps)
    net.set_spike_state(True)
    if weights:
        ck=torch.load(weights,map_location="cpu",weights_only=True)
        state=ck.get("model_state_dict",ck)
        net.load_state_dict({k.removeprefix("module."):v for k,v in state.items()},strict=True)
    return net

@functools.lru_cache(None)
def cutoff(t,alpha=.5,decay=1.,base=1.):
    # Before the first event u_t = x * sum(decay**i). Unique positive crossing.
    assert t>=1 and 0<=decay<=1 and 0<=alpha<=.5
    lo,hi=0.,1.
    for _ in range(60):
        x=(lo+hi)/2
        u=x*sum(decay**i for i in range(t))
        rect=.5+.5*math.tanh(3*(u-.5))/math.tanh(1.5) if u<1 else u**(1/3)
        if rect>.5*(base+alpha/(1+math.exp(-x))+1e-6):hi=x
        else:lo=x
    return (lo+hi)/2

def mpr(u):
    # Same branches as the supplement. Clamping inside the unselected branch
    # avoids undefined fractional powers in backward.
    mid=.5+.5*(3*(u-.5)).tanh()/math.tanh(1.5)
    return torch.where(u>1,u.clamp_min(1).pow(1/3),
           torch.where(u<0,1-(1-u).clamp_min(1).pow(1/3),
           torch.where((u>0)&(u<1),mid,u)))

def repeated(x,t,alpha=.5,decay=1.,base=1.):
    threshold=base+alpha*x.sigmoid()+1e-6
    u=torch.zeros_like(x)
    out=[]
    for _ in range(t):
        u=u*decay+x
        a=mpr(u)/threshold
        proxy=a.clamp(0,1)
        s=((a>.5).to(x.dtype)-proxy).detach()+proxy
        out.append(s)
        u=u-s
    return torch.stack(out).max(0).values

def gate(x,t,kind='aptec',alpha=.5,decay=1.,base=1.):
    if kind=='aptec':return repeated(x,t,alpha,decay,base)
    th=cutoff(t,alpha,decay,base)
    if kind=='static':return (x>th).to(x.dtype)
    if kind!='matched':raise ValueError(kind)
    # Single-step surrogate centered at the analytical effective threshold.
    p=(x-th+.5).clamp(0,1)
    return ((x>th).to(x.dtype)-p).detach()+p

def gather(x,idx):
    b,n,c=x.shape
    rows=idx+n*torch.arange(b,device=x.device).view(-1,1,1)
    return F.embedding(rows,x.reshape(b*n,c))

def project(x,layer):
    w=layer[0].conv.weight[:,:,0,0]
    a,b=w.chunk(2,1)
    return F.linear(x,a),F.linear(x,b-a)

def edge_values(x,idx,layer,training):
    p,q=project(x,layer)
    bn=layer[1].bn3
    if training:
        # Preserve BN statistics over all B*N*k messages including duplicates.
        z=gather(p,idx)+q.unsqueeze(2)
        return bn(z.permute(0,3,1,2).unsqueeze(2)).squeeze(2).permute(0,2,3,1)
    scale=bn.weight*torch.rsqrt(bn.running_var+bn.eps)
    return gather(p*scale,idx),(q-bn.running_mean)*scale+bn.bias

def readout(net,xs):
    model=net.model
    h=model.conv5(torch.cat(xs,2).transpose(1,2).unsqueeze(0))[0]
    def pooled(pool):
        return model.conv5leakeyRelu(pool(h,1).squeeze(-1).repeat(net.step,1,1))
    a=torch.cat((pooled(F.adaptive_max_pool1d),pooled(F.adaptive_avg_pool1d)),2)
    a=model.dp1(model.leakyRelu1(model.bn6(model.linear1(a))))
    a=model.dp2(model.leakyRelu2(model.bn7(model.linear2(a))))
    return model.linear3(a).mean(0)

def certified_bits(x,idx,layer,theta,trace=None):
    """Reference implementation of selective OR. Compare only unresolved pairs.
    Equivalent to the factored threshold for finite values, including negative BN scales.
    """
    p,q=project(x,layer)
    bn=layer[1].bn3
    s=bn.weight*torch.rsqrt(bn.running_var+bn.eps)
    p=p*s
    q=(q-bn.running_mean)*s+bn.bias
    y=p.amin(1,keepdim=True)+q>theta
    possible=p.amax(1,keepdim=True)+q>theta
    b,i,c=torch.where(possible&~y)
    reads=0
    for j in range(idx.shape[-1]):
        if not len(b):break
        reads+=len(b)
        hit=p[b,idx[b,i,j],c]+q[b,i,c]>theta
        y[b[hit],i[hit],c[hit]]=True
        keep=~hit
        b,i,c=b[keep],i[keep],c[keep]
    if trace is not None:trace.setdefault('reads',[]).append([reads,y.numel()*idx.shape[-1]])
    return y.to(x.dtype)

def forward(net,pos,mode='factor',kind='static',route='max',alpha=.5,decay=1.,trace=None,graph='dynamic',base=1.,return_graph=False):
    if return_graph and mode!='factor':raise ValueError('Dense tasks use the factored graph')
    if mode=='native':return net(pos)['x']
    if mode not in ('factor','median','union','canonical','quotient','spatial','certified'):raise ValueError(mode)
    if net.training and kind=='static':raise ValueError('use matched or aptec for training')
    if net.training and mode not in ('factor','canonical','spatial'):raise ValueError('evaluation path only')
    m=net.model
    if mode=='spatial':
        # Canonicalize xyz before the graph, then map all latent points back.
        from boundary import spatial_order
        pos,undo,secondary=spatial_order(pos)
    x=pos
    xs=[]
    for stage in range(1,5):
        layer=getattr(m,'conv'+str(stage))
        search=pos if graph=='xyz' or (graph=='partial' and stage==2) else x
        if mode=='certified':
            if kind!='static' or route!='max':raise ValueError('certificate is for eval with static gate')
            idx=m.knn(search.transpose(1,2),m.k)
            x=certified_bits(x,idx,layer,cutoff(net.step,alpha,decay,base),trace)
            if trace is not None:trace.setdefault('bits',[]).append(x)
            xs.append(x)
            continue
        if mode in ('median','union','quotient') and stage>1 and graph=='dynamic':
            from boundary import aggregate
            z=aggregate(x,layer,m.k,mode,trace)
        else:
            if mode=='canonical':
                from boundary import canonical_knn
                idx=canonical_knn(search,m.k)
            elif mode=='spatial' and stage>1 and graph=='dynamic':
                d=x.sum(2)
                d=d[:,:,None]+d[:,None,:]-2*torch.bmm(x,x.transpose(1,2))
                idx=(d+secondary).topk(m.k,dim=-1,largest=False).indices
            else:
                idx=m.knn(search.transpose(1,2),m.k)
            if net.training or route!='max':
                if net.training:
                    e=edge_values(x,idx,layer,True)
                else:
                    p,q=edge_values(x,idx,layer,False)
                    e=p+q.unsqueeze(2)
                z=e.max(2).values
            else:
                p,q=edge_values(x,idx,layer,False)
                z=p.max(2).values+q
        if route=='max':
            y=gate(z,net.step,kind,alpha,decay,base)
        else:
            if mode not in ('factor','canonical'):raise ValueError('invalid route')
            if net.step!=1:raise ValueError('routing controls require T=1')
            s=gate(e,1,kind,alpha,decay,base)
            if route=='first':y=s.max(2).values
            elif route=='uniform':y=s.amax(2)
            elif route=='argmax':y=s.gather(2,e.argmax(2,keepdim=True)).squeeze(2)
            else:raise ValueError(route)
        if trace is not None:
            saved=y.gather(1,undo[...,None].expand_as(y)) if mode=='spatial' else y
            trace.setdefault('bits',[]).append(saved.detach())
        x=y
        xs.append(y)
    if return_graph:return torch.cat(xs,dim=2)
    return readout(net,xs)

def training_loss(net,pos,y,kind='matched',consistency=0.,route='max',alpha=.5,decay=1.,graph='dynamic',mode='factor',base=1.):
    # A permutation changes boundary choices but leaves the geometric input intact.
    if consistency:
        if mode!='factor':raise ValueError('perturb native neighbor ties with factor mode')
        perm=torch.rand(pos.shape[:2],device=pos.device).argsort(-1)
        pos=torch.cat((pos,pos.gather(1,perm[...,None].expand_as(pos))),0)
        y=y.repeat(2)
    pred=forward(net,pos,mode,kind,route,alpha,decay,graph=graph,base=base)
    loss=F.cross_entropy(pred,y,label_smoothing=.2)
    if consistency:
        a,b=F.log_softmax(pred/2,dim=1).chunk(2)
        loss=loss+2*consistency*((a.exp()-b.exp())*(a-b)).sum(1).mean()
    return loss,pred
