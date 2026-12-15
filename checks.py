"""Executable controls for the claims. No downloaded data needed."""
import torch,json,itertools,math,copy
from backbone import (build,forward,gate,cutoff,repeated,project,training_loss)
from boundary import rank_for,single
from models.spike_layer_adaptive import AdLIFAct
from pathlib import Path

def run():
    torch.manual_seed(103)
    torch.set_num_threads(2)
    stats={}
    for steps in (1,2,4,8):
        x=torch.linspace(-3,3,200001)
        neuron=AdLIFAct(steps);neuron.set_spike_state(True)
        y=neuron(x.repeat(steps,1)).max(0).values
        z=gate(x,steps,'static')
        stats['T'+str(steps)]={'theta':cutoff(steps),'disagreements':int((y!=z).sum())}
        assert (y==z).all()
    tests=0
    for b in range(1,11):
        for r in range(1,b+1):
            for a in range(b+1):
                hits=sum(any(i<a for i in sub) for sub in itertools.combinations(range(b),r))
                assert (2*hits>=math.comb(b,r))==(a>=rank_for(b,r))
                tests+=1
    stats['enumerated_shell_counts']=tests
    # Direct median at the layer, including negative weights, duplicate codes and tied distances.
    net=build(k=3).eval()
    with torch.no_grad():
        l=net.model.conv2
        l[1].bn3.weight[::2]*=-1
        h=torch.zeros(9,64);h[1:7,:6]=torch.eye(6);h[7,0]=1;h[8,:3]=1
        v=single(h,l,3,'median')
        z=h[:,None,:].expand(-1,len(h),-1)
        e=torch.cat((z.transpose(0,1)-z,z),-1)
        scores=l(e.permute(2,0,1).unsqueeze(0).unsqueeze(0))[0,0].permute(1,2,0)
        for i,row in enumerate((h[:,None]-h[None,:]).square().sum(-1)):
            d=row.kthvalue(3).values
            core=torch.where(row<d)[0].tolist()
            shell=torch.where(row==d)[0].tolist()
            choices=list(itertools.combinations(shell,3-len(core)))
            vals=torch.stack([scores[i,core+list(sub)].amax(0) for sub in choices])
            exact=vals.sort(0).values[len(vals)//2]
            assert torch.allclose(v[i],exact,atol=2e-6)
        stats['median_channels']=len(h)*v.shape[1]
    # Numerical gradients through the original T=1 activation under different tie policies.
    e=torch.randn(512,20,requires_grad=True)
    binary=gate(e,1)
    cont=gate(e.max(-1).values,1)
    first=binary.max(-1).values
    uni=binary.amax(-1)
    arg=binary.gather(1,e.argmax(-1,keepdim=True)).flatten()
    assert torch.equal(cont,first) and torch.equal(first,uni) and torch.equal(first,arg)
    def deriv(a):return torch.autograd.grad(a.sum(),e,retain_graph=True)[0]
    grad=deriv(cont)
    assert torch.equal(grad,deriv(arg))
    stats['gradient_differing_rows']={k:int((deriv(a)!=grad).any(1).sum()) for k,a in [('first',first),('uniform',uni),('argmax',arg)]}
    # A structured input places more contenders inside the STE interval.
    u=torch.rand(512,20,requires_grad=True)*.8
    bits=gate(u,1);winner=gate(u.max(-1).values,1)
    def g(v):return torch.autograd.grad(v.sum(),u,retain_graph=True)[0]
    stats['bounded_gradient_differing_rows']={k:int((g(a)!=g(winner)).any(1).sum()) for k,a in [('first',bits.max(-1).values),('uniform',bits.amax(-1)),('argmax',bits.gather(1,u.argmax(-1,keepdim=True)).flatten())]}
    # Check native and factored execution end to end.
    x=torch.randn(4,64,3)
    for steps in (1,4):
        n=build(steps=steps,k=10).eval()
        for i in range(1,5):
            bn=getattr(n.model,'conv'+str(i))[1].bn3
            with torch.no_grad():
                bn.weight[::2]*=-1
                bn.bias.uniform_(-.15,.15)
        with torch.no_grad():
            ref=forward(n,x,'native')
            errors={}
            for mode in ('factor','quotient','median','union','canonical','spatial','certified'):
                z=forward(n,x,mode)
                if mode in ('factor','quotient','certified'):
                    errors[mode]=float((z-ref).abs().max())
                    assert torch.equal(z,ref)
                if mode in ('median','union','canonical','spatial'):
                    y=forward(n,x[:,torch.randperm(64)],mode)
                    assert torch.equal(z,y)
            stats['T%d_logit_max_abs_error'%steps]=errors
    # Exercise optimizer paths and confirm finite gradients.
    for mode,kind,route,c in [('factor','aptec','max',0),('factor','matched','max',.1),('spatial','matched','max',0),('factor','aptec','argmax',0),('factor','aptec','uniform',0),('factor','aptec','first',0)]:
        n=build(k=10,steps=1 if route!='max' else 4).train()
        loss,_=training_loss(n,x,torch.arange(4),kind,c,route,mode=mode)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in n.parameters() if p.grad is not None)
        assert n.model.conv1[0].conv.weight.grad.abs().sum()>0
    stats['backward_cases']=6
    print(stats)
    Path('results').mkdir(exist_ok=True)
    Path('results/checks.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':run()
