"""Training arms for a single device. The pilot's legacy train.py remains separately usable."""
from pathlib import Path
from types import SimpleNamespace
import os, json, time, random
import torch
import torch.nn.functional as F
from backbone import build, forward, training_loss, edge_values, dgcnn_spiking
from data import augment

# Empty override means factored convolution, full graph recurrence during training.
ARMS={
 'native':dict(mode='native'), 'factor':{}, 'matched':dict(kind='matched'),
 'spatial':dict(mode='spatial'), 'consistency':dict(consistency=.25),
 'ann':dict(mode='ann'), 'rt':dict(mode='rt',small=True), 'factor_small':dict(small=True),
 't1':dict(steps=1), 't2':dict(steps=2), 't6':dict(steps=6),
 'matched_t1':dict(kind='matched',steps=1), 'matched_t2':dict(kind='matched',steps=2),
 'first':dict(steps=1,route='first'), 'uniform':dict(steps=1,route='uniform'),
 'argmax':dict(steps=1,route='argmax'),
 'fixed_t1':dict(steps=1,alpha=0.), 'fixed':dict(alpha=0.),
 'fixed125':dict(alpha=0.,base=1.25), 'fixed150':dict(alpha=0.,base=1.5),
 'leak':dict(decay=.8), 'k10':dict(k=10), 'k40':dict(k=40),
 'xyz':dict(graph='xyz'), 'partial':dict(graph='partial'),
 'blocks':dict(kind='matched',groups=8)
}
SUITES={
 'core':['native','factor','matched'],
 'accuracy':['native','factor','matched','spatial','consistency','blocks'],
 'routing':['t1','first','uniform','argmax'],
 'time':['factor','t1','t2','t6','matched','matched_t1','matched_t2','rt','factor_small'],
 'threshold':['t1','fixed_t1','factor','fixed','fixed125','fixed150','leak'],
 'graph':['factor','spatial','consistency','k10','k40','xyz','partial'],
 'controls':['ann','native','rt','factor_small','blocks'],
 'all':list(ARMS),'smoke':list(ARMS),'preflight':list(ARMS)
}
def recipe(name,a):
    cfg=dict(mode='factor',kind='aptec',steps=4,k=20,graph='dynamic',route='max',
             alpha=.5,base=1.,decay=1.,consistency=0.,groups=1,small=False)
    cfg.update(ARMS[name])
    cfg['points']=a.points//cfg['groups']
    cfg['batch']=min(8,a.batch) if cfg['small'] else a.batch
    if cfg['points']<cfg['k'] or cfg['points']*cfg['groups']!=a.points:
        raise ValueError('Points must divide into the requested groups, each with at least k sites.')
    return cfg

def model(c,classes):
    if c['mode']=='ann':
        return dgcnn_spiking(SimpleNamespace(k=c['k'],output_channels=classes,dp_rate=.5))
    return build(classes,c['k'],c['steps'])

def rt(net,pos):
    """Recompute every feature graph each time. Shared BN across time and batch, no temporal OR."""
    m=net.model
    t,b,n=net.step,*pos.shape[:2]
    x=pos.repeat(t,1,1)
    blocks=[]
    for i in range(1,5):
        layer=getattr(m,'conv'+str(i))
        idx=m.knn(x.transpose(1,2),m.k)
        if net.training:z=edge_values(x,idx,layer,True).max(2).values
        else:
            p,q=edge_values(x,idx,layer,False)
            z=p.max(2).values+q
        x=getattr(m,'conv%dleakeyRelu'%i)(z.reshape(t,b,n,-1)).flatten(0,1)
        blocks.append(x)
    h=m.conv5[0].conv(torch.cat(blocks,2).transpose(1,2))
    h=m.conv5[1](h.reshape(t,b,-1,n))
    a=torch.cat([m.conv5leakeyRelu(h.max(-1).values),m.conv5leakeyRelu(h.mean(-1))],2)
    a=m.dp1(m.leakyRelu1(m.bn6(m.linear1(a))))
    a=m.dp2(m.leakyRelu2(m.bn7(m.linear2(a))))
    return m.linear3(a).mean(0)

def options(c):
    return {k:c[k] for k in ['mode','route','graph','alpha','base','decay']}

def infer(net,z,c):
    if c['mode']=='ann':return net(z)['x']
    if c['mode']=='rt':return rt(net,z)
    return forward(net,z,**options(c))

def loss_fn(net,z,y,c):
    if c['mode'] in ['native','ann','rt']:
        p=infer(net,z,c)
        return F.cross_entropy(p,y,label_smoothing=.2),p
    return training_loss(net,z,y,kind=c['kind'],consistency=c['consistency'],**options(c))

def save(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    if path.suffix=='.pt':torch.save(value,tmp)
    else:tmp.write_text(value if isinstance(value,str) else json.dumps(value,indent=2,allow_nan=False))
    os.replace(tmp,path)

def read(path):
    return torch.load(path,weights_only=True,map_location='cpu')

def sync(device):
    if device=='cuda':torch.cuda.synchronize()

def train(root,c,meta,data,a,seed):
    x,y,t,v,e=data
    x=x[:,:c['points']]
    device=a.device
    torch.manual_seed(seed)
    random.seed(seed)
    net=model(c,a.classes).to(device)
    opt=torch.optim.SGD(net.parameters(),lr=a.lr,momentum=.9,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=a.lr*.01)
    last=root/'last.pt'
    best=-1
    history=[]
    if last.exists():
        state=read(last)
        if state['meta']!=meta:raise ValueError('Incompatible resume. Choose a fresh output directory.')
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        sched.load_state_dict(state['scheduler'])
        history=state['history']
        best=state['best']
        torch.set_rng_state(state['rng'])
        if device=='cuda':torch.cuda.set_rng_state(state['cuda'])
        del state
        print('Resuming after epoch',len(history),flush=True)
    for epoch in range(len(history),a.epochs):
        net.train()
        sync(device)
        if device=='cuda':torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        hits=total=0
        losses=0.
        lr=opt.param_groups[0]['lr']
        for ids in t[torch.randperm(len(t))].split(c['batch']):
            if len(ids)==1:continue
            z=augment(x[ids].to(device))
            target=y[ids].to(device)
            opt.zero_grad(set_to_none=True)
            loss,p=loss_fn(net,z,target,c)
            if not torch.isfinite(loss):raise ArithmeticError('nonfinite loss')
            loss.backward()
            opt.step()
            hits+=int((p[:len(ids)].argmax(1)==target).sum())
            total+=len(ids)
            losses+=float(loss.detach())*len(ids)
            if a.suite=='preflight':break
        sync(device)
        elapsed=time.perf_counter()-start
        peak=torch.cuda.max_memory_allocated() if device=='cuda' else None
        sched.step()
        net.eval()
        with torch.inference_mode():
            parts=v.split(c['batch'])
            if a.suite=='preflight':parts=parts[:1]
            pred=torch.cat([infer(net,x[ids].to(device),c).cpu() for ids in parts])
            if not torch.isfinite(pred).all():raise ArithmeticError('nonfinite logits')
        correct=int((pred.argmax(1)==y[v[:len(pred)]]).sum())
        row=dict(epoch=epoch+1,lr=lr,train_loss=losses/total,train=hits/total,val=correct/len(pred),
                 train_seconds=elapsed,objects_s=total/elapsed,peak_allocated_bytes=peak)
        history.append(row)
        print(root.name,row,flush=True)
        # The last checkpoint contains the best state too, so either side of an interrupted save is safe.
        if correct>best:
            best=correct
            winner=dict(model_state_dict={k:w.detach().cpu().clone() for k,w in net.state_dict().items()},
                        epoch=epoch+1,config=meta)
        elif 'winner' not in locals():
            winner=read(last)['winner']
        save(last,dict(meta=meta,model=net.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
              history=history,best=best,winner=winner,rng=torch.get_rng_state(),
              cuda=torch.cuda.get_rng_state() if device=='cuda' else None))
        if winner['epoch']==epoch+1:save(root/'best.pt',winner)
        save(root/'history.jsonl',''.join(json.dumps(r)+'\n' for r in history))
    state=read(last)
    save(root/'best.pt',state['winner'])
    save(root/'history.jsonl',''.join(json.dumps(r)+'\n' for r in history))
    net.load_state_dict(state['winner']['model_state_dict'])
    return net.eval(),dict(epoch=state['winner']['epoch'],val_oa=100*max(r['val'] for r in history),
                 train_s=sum(r['train_seconds'] for r in history),
                 train_peak_bytes=max((r['peak_allocated_bytes'] or 0 for r in history)) or None)

