"""Pointwise spatial spike counts for ShapeNetPart and S3DIS block segmentation."""
import hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from backbone import build,forward,edge_values,mpr
from experiment import read,save
from benchmark_data import fingerprint,PARTS

PART_CLASSES='Airplane Bag Cap Car Chair Earphone Guitar Knife Lamp Laptop Motorbike Mug Pistol Rocket Skateboard Table'.split()
PART_COUNTS=(4,2,2,4,4,3,3,2,4,2,6,2,3,3,3,3)
ROOM_CLASSES='ceiling floor wall beam column window door table chair sofa bookcase board clutter'.split()
OWNER=torch.repeat_interleave(torch.arange(16),torch.tensor(PART_COUNTS))

def load_dense(root,task):
    import h5py
    if task=='part':
        names=list(PARTS)
        rooms=None
        files=[root/k for k in names]
    else:
        names=[Path(s).name for s in (root/'all_files.txt').read_text().split()]
        rooms=np.array((root/'room_filelist.txt').read_text().split())
        files=[root/k for k in names]+[root/'room_filelist.txt',root/'all_files.txt']
    sizes=[]
    for name in names:
        with h5py.File(root/name,'r') as f:sizes.append(len(f['data']))
    n=sum(sizes)
    points=2048 if task=='part' else 4096
    data=np.empty((n,points,3 if task=='part' else 9),np.float32)
    target=np.empty((n,points),np.int16)
    cats=np.zeros(n,np.int64)
    splits=np.zeros(n,np.int8)
    offset=0
    for name,num in zip(names,sizes):
        sl=slice(offset,offset+num)
        with h5py.File(root/name,'r') as f:
            if f['data'].shape[1:]!=data.shape[1:]:raise ValueError('Wrong point/channel count '+name)
            data[sl]=f['data'][:]
            if task=='part':
                cats[sl]=f['label'][:].reshape(num)
                target[sl]=f['seg' if 'seg' in f else 'pid'][:].reshape(num,points)
                splits[sl]=2 if name.startswith('test') else (1 if name.startswith('val') else 0)
                if target[sl].min()<0 or target[sl].max()>=50 or not np.all(OWNER.numpy()[target[sl]]==cats[sl,None]):
                    raise ValueError('Expected global part IDs in canonical category order')
            else:target[sl]=f['label'][:].reshape(num,points)
            if not np.isfinite(data[sl]).all():raise ValueError('Nonfinite coordinates')
        offset+=num
    if task=='s3dis':
        if len(rooms)!=n or target.min()<0 or target.max()>=13:raise ValueError('Invalid S3DIS data')
        held=np.char.startswith(rooms,'Area_5_')
        training=np.unique(rooms[~held])
        val=np.random.default_rng(112).permutation(training)[:max(1,round(len(training)*.1))]
        splits[np.isin(rooms,val)]=1
        splits[held]=2
    if set(splits)!={0,1,2}:raise ValueError('Missing train, validation or test rows')
    sha=hashlib.sha256()
    for f in files:sha.update((f.name+':'+fingerprint(f)).encode())
    return torch.from_numpy(data),torch.from_numpy(target),torch.from_numpy(cats),torch.from_numpy(splits),sha.hexdigest()

def synthetic(task):
    g=torch.Generator().manual_seed(41)
    part=task=='part'
    n=9
    x=torch.randn(n,48 if part else 96,3 if part else 9,generator=g)
    c=torch.arange(n)%3
    y=torch.randint(0,13,x.shape[:2],generator=g)
    if part:
        for i in range(n):
            codes=torch.where(OWNER==c[i])[0]
            y[i]=codes[torch.randint(len(codes),(x.shape[1],),generator=g)]
    return x,y,c,torch.arange(n)//3,'SMOKE'

DENSE_ARMS = ("spatial", "global", "time1", "rate4", "unrolled4", "shuffle")


def sequence_codes(graph,pos,unrolled):
    """Two explicit T=4 alternatives. Rate rebuilds on counts. Unrolled rebuilds per step."""
    m=graph.model
    x=pos.repeat(4,1,1) if unrolled else pos
    bits=[]
    for i in range(1,5):
        idx=m.knn(x.transpose(1,2),m.k)
        layer=getattr(m,"conv"+str(i))
        if graph.training:
            z=edge_values(x,idx,layer,True).max(2).values
        else:
            p,q=edge_values(x,idx,layer,False)
            z=p.max(2).values+q
        seq=z.reshape(4,len(pos),pos.size(1),-1) if unrolled else z.unsqueeze(0).expand(4,-1,-1,-1)
        mem=torch.zeros_like(seq[0])
        spikes=[]
        for current in seq.unbind(0):
            mem=mem+current
            val=mpr(mem)/(1.+.5*current.sigmoid()+1.e-6)
            surrogate=val.clamp(0,1)
            s=((val>.5).float()-surrogate).detach()+surrogate
            spikes.append(s)
            mem=mem-s
        train=torch.stack(spikes)
        bits.append(train.mean(0))
        x=train.flatten(0,1) if unrolled else bits[-1]
    return torch.cat(bits,dim=-1)


class SpatialSegmentation(nn.Module):
    def __init__(self,task,arm="spatial"):
        super().__init__()
        self.part=task=='part'
        self.arm=arm
        self.graph=build(steps=1 if arm=="time1" else 4)
        # Keep the same four graph blocks. The object-level decoder is unused.
        for name,param in self.graph.named_parameters():
            if not name.startswith(tuple('model.conv'+str(i)+'.' for i in range(1,5))) and not name.startswith(('model.bn1.','model.bn2.','model.bn3.','model.bn4.')):
                param.requires_grad_(False)
        self.proj=nn.Linear(512,128,bias=False)
        self.head=nn.Sequential(nn.Conv1d(512+128+128+(19 if self.part else 9),256,1,bias=False),
              nn.BatchNorm1d(256),nn.LeakyReLU(.2),nn.Dropout(.3),nn.Conv1d(256,128,1,bias=False),
              nn.BatchNorm1d(128),nn.LeakyReLU(.2),nn.Conv1d(128,50 if self.part else 13,1))
        self.register_buffer('owner',OWNER.clone())
    def forward(self,inputs,categories):
        pos=inputs[:,:,:3]
        pos=pos-pos.mean(1,keepdim=True)
        pos=pos/pos.norm(dim=-1,keepdim=True).amax(1,keepdim=True).clamp_min(1e-6)
        if self.training:
            pos=pos*pos.new_empty(len(pos),1,3).uniform_(.8,1.2)
        if self.arm in ("rate4","unrolled4"):
            bits=sequence_codes(self.graph,pos,self.arm=="unrolled4")
        else:
            bits=forward(self.graph,pos,kind="aptec" if self.training else "static",return_graph=True)
        # A 3 x 3 x 3 lattice. Project channels, pool each cell, then interpolate back at every site.
        u=pos/pos.norm(dim=-1,keepdim=True).amax(1,keepdim=True).clamp_min(1e-6)
        a,b,c=(1-(u[...,None]-u.new_tensor([-1.,0.,1.])).abs()).clamp_min(0).unbind(2)
        phi=(a[...,None,None]*b[...,None,:,None]*c[...,None,None,:]).flatten(2)
        z=self.proj(bits)
        if self.arm=="global":
            spatial=z.mean(1,keepdim=True).expand_as(z)
        else:
            # Storage order is randomized per object before this fixed derangement.
            values=z.roll(1,dims=1) if self.arm=="shuffle" else z
            cells=torch.bmm(phi.transpose(1,2),values)/phi.sum(1).unsqueeze(2).clamp_min(1e-6)
            spatial=torch.bmm(phi,cells)
        context=z.amax(1,keepdim=True).expand_as(z)
        other=F.one_hot(categories,16).float()[:,None].expand(-1,pos.shape[1],-1) if self.part else inputs[:,:,3:]
        h=torch.cat([bits,spatial,context,pos,other],dim=-1)
        logits=self.head(h.transpose(1,2))
        if self.part:logits=logits.masked_fill(self.owner[None,:,None]!=categories[:,None,None],-1e4)
        return logits

def metrics(task,pred,y,cat):
    if task=='part':
        per=[]
        for a,b,c in zip(pred,y,cat):
            iou=[]
            for label in np.flatnonzero(OWNER.numpy()==c):
                u=(a==label)|(b==label)
                iou.append(((a==label)&(b==label)).sum()/u.sum() if u.any() else 1.)
            per.append(float(np.mean(iou)))
        by={name:100*float(np.mean(np.asarray(per)[cat==k])) for k,name in enumerate(PART_CLASSES) if np.any(cat==k)}
        return dict(instance_miou=100*float(np.mean(per)),class_miou=float(np.mean(list(by.values()))),
                    per_category=by,shapes=len(per))
    confusion=np.zeros((13,13),dtype=np.int64)
    for start in range(0,len(y),256):
        key=y[start:start+256].astype('int64')*13+pred[start:start+256]
        confusion+=np.bincount(key.ravel(),minlength=169).reshape(13,13)
    d=confusion.diagonal()
    den=confusion.sum(0)+confusion.sum(1)-d
    per={k:100*float(d[i]/den[i]) if den[i] else None for i,k in enumerate(ROOM_CLASSES)}
    return dict(miou=float(np.mean([v for v in per.values() if v is not None])),oa=100*float(d.sum()/confusion.sum()),
                per_class=per,points=int(confusion.sum()),confusion=confusion.tolist())

@torch.inference_mode()
def evaluate(net,x,y,cat,ids,a,points,save_to=None):
    net.eval()
    # Independent fixed permutation per block. Cover every stored point exactly once.
    g=torch.Generator().manual_seed(721)
    all_pred=[]
    for ix in ids.split(a.batch):
        rows=x[ix].to(a.device)
        order=torch.rand(len(ix),rows.shape[1],generator=g).argsort(1).to(a.device)
        pred=torch.empty_like(order)
        for col in order.split(points,1):
            logits=net(rows.gather(1,col[...,None].expand(-1,-1,rows.shape[-1])),cat[ix].to(a.device))
            if not torch.isfinite(logits).all():raise ArithmeticError('Nonfinite predictions')
            pred.scatter_(1,col,logits.argmax(1))
        all_pred.append(pred.byte().cpu())
    pred=torch.cat(all_pred).numpy()
    truth=y[ids].numpy()
    cats=cat[ids].numpy()
    if save_to is not None:np.savez_compressed(save_to,ids=ids.numpy(),labels=truth,pred=pred,categories=cats)
    return metrics(a.task,pred,truth,cats)

def fit(a,data,seed):
    x,y,c,split,sha=data
    t,v,e=(torch.where(split==k)[0] for k in range(3))
    points=48 if a.smoke else (2048 if a.task=='part' else 1024)
    root=a.out/a.task/('seed_'+str(seed))/a.arm
    root.mkdir(parents=True,exist_ok=True)
    meta=dict(task=a.task,arm=a.arm,seed=seed,dataset_sha256=sha,epochs=a.epochs,batch=a.batch,points=points,device=a.device,
              purpose='synthetic' if a.smoke else 'research',code=a.hashes)
    if (root/'config.json').exists() and json.loads((root/'config.json').read_text())!=meta:
        raise ValueError('Different training configuration. Select a new root.')
    if (root/'report.json').exists() and (root/'predictions.npz').exists():
        print('Completed',root)
        return
    save(root/'config.json',meta)
    np.savez(root/'splits.npz',train=t.numpy(),val=v.numpy(),test=e.numpy())
    torch.manual_seed(seed)
    net=SpatialSegmentation(a.task,a.arm).to(a.device)
    opt=torch.optim.SGD([p for p in net.parameters() if p.requires_grad],lr=.1,momentum=.9,weight_decay=1e-5)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs,eta_min=.001)
    metric='instance_miou' if a.task=='part' else 'miou'
    history=[];best=-1;winner=None
    last=root/'last.pt'
    if last.is_file():
        state=read(last)
        if state['meta']!=meta:raise ValueError('Resume mismatch')
        net.load_state_dict(state['network'])
        opt.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['schedule'])
        history,best,winner=state['history'],state['best'],state['winner']
        torch.set_rng_state(state['rng'])
        if a.device=='cuda':torch.cuda.set_rng_state(state['cuda_rng'])
        del state
    for ep in range(len(history),a.epochs):
        net.train()
        if a.device=='cuda':torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter();loss_sum=0
        for ix in t[torch.randperm(len(t))].split(a.batch):
            rows=x[ix].to(a.device)
            sel=torch.rand(len(ix),rows.shape[1],device=a.device).argsort(1)[:,:points]
            batch=rows.gather(1,sel[...,None].expand(-1,-1,rows.size(-1)))
            labels=y[ix].long().to(a.device).gather(1,sel)
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(net(batch,c[ix].to(a.device)),labels)
            if not torch.isfinite(loss):raise ArithmeticError('Nonfinite loss')
            loss.backward()
            opt.step()
            loss_sum+=float(loss.detach())*len(ix)
        peak=torch.cuda.max_memory_allocated() if a.device=='cuda' else None
        schedule.step()
        valid=evaluate(net,x,y,c,v,a,points)
        score=valid[metric]
        row=dict(epoch=ep+1,train_loss=loss_sum/len(t),validation=score,seconds=time.perf_counter()-start,peak_bytes=peak)
        history.append(row)
        if score>best:
            best=score
            winner=dict(epoch=ep+1,validation=valid,network={k:w.detach().cpu().clone() for k,w in net.state_dict().items()})
        save(last,dict(meta=meta,network=net.state_dict(),optimizer=opt.state_dict(),schedule=schedule.state_dict(),
                       rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if a.device=='cuda' else None,
                       winner=winner,best=best,history=history))
        save(root/'history.json',history)
        print(a.task,seed,row,flush=True)
    save(root/"history.json",history)
    save(root/'best.pt',winner)
    save(root/'locked.json',dict(epoch=winner['epoch'],validation=winner['validation'],metric=metric))
    net.load_state_dict(winner['network'])
    result=evaluate(net,x,y,c,e,a,points,root/'predictions.npz')
    gpu=torch.cuda.get_device_name() if a.device=='cuda' else 'cpu'
    save(root/'report.json',dict(**meta,epoch=winner['epoch'],test=result,gpu=gpu))
    print('Test',a.task,seed,result[metric],flush=True)
