from pathlib import Path
import numpy as np
import torch

def load(path,classes=10,n=1024):
    path=Path(path)
    if path.suffix=='.npz':
        d=np.load(path)
        if 'names' in d:
            names=d['names']
            y=np.unique([s.split('/')[1] for s in names],return_inverse=True)[1]
            test=np.array(['/test/' in s for s in names])
        else:
            y=d['y'].astype(int);test=d['test'].astype(bool)
        x=d['x'][:,:n,:3].astype('f')
        if x.shape[1]!=n or set(np.unique(y))!=set(range(classes)):raise ValueError('data mismatch')
    else:
        root=path/f'modelnet{classes}'
        cats=Path(str(root)+'_shape_names.txt').read_text().split()
        names=[];test=[]
        for split in ('train','test'):
            ids=Path(str(root)+'_'+split+'.txt').read_text().split()
            names+=ids;test+=[split=='test']*len(ids)
        x=[];y=[]
        for name in names:
            cat=name.rsplit('_',1)[0]
            a=np.loadtxt(path/cat/(name+'.txt'),delimiter=',',max_rows=n,dtype=np.float32)[:,:3]
            a-=a.mean(0);a/=np.linalg.norm(a,axis=1).max()
            x.append(a);y.append(cats.index(cat))
        x=np.stack(x);y=np.array(y);test=np.array(test)
    return torch.from_numpy(x),torch.tensor(y,dtype=torch.long),torch.tensor(test,dtype=torch.bool)

def partitions(y,test,seed=112):
    rng=np.random.default_rng(seed)
    val=np.zeros(len(y),bool)
    for i in y.unique():
        ix=np.flatnonzero(((y==i)&~test).numpy())
        val[rng.permutation(ix)[:max(1,round(.1*len(ix)))]]=True
    v=torch.from_numpy(val)
    return tuple(torch.where(a)[0] for a in (~(test|v),v,test))

def augment(x):
    n=len(x)
    p=torch.rand(x.shape[:2],device=x.device).argsort(1)
    x=x.gather(1,p[...,None].expand_as(x))
    return x*torch.empty(n,1,3,device=x.device).uniform_(2/3,1.5)+torch.empty(n,1,3,device=x.device).uniform_(-.2,.2)

