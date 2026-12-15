"""Build a deterministic cache of point clouds from ModelNet10."""
import numpy as np, zipfile, sys, zlib
from concurrent.futures import ProcessPoolExecutor

def render(item):
    path,name=item
    if not hasattr(render,'archive'):render.archive=zipfile.ZipFile(path)
    raw=render.archive.read(name).replace(b'OFF',b'',1)
    a=np.fromstring(raw,sep=' ')
    n,m=map(int,a[:2])
    v=a[3:3+3*n].reshape(n,3)
    f=a[3+3*n:].astype(int)
    if len(f)==4*m and (f[::4]==3).all(): t=f.reshape(m,4)[:,1:]
    else:
        t=[]; i=0
        for _ in range(m):
            for j in range(2,f[i]):t.append([f[i+1],f[i+j],f[i+j+1]])
            i+=f[i]+1
        t=np.array(t)
    A,B,C=v[t].transpose(1,0,2)
    area=np.linalg.norm(np.cross(B-A,C-A),axis=1)
    rng=np.random.default_rng(zlib.crc32(name.encode()))
    idx=rng.choice(len(t),1024,p=area/area.sum())
    u,w=np.sort(rng.random((2,len(idx),1)),axis=0)
    points=A[idx]*u+B[idx]*(w-u)+C[idx]*(1-w)
    points -= points.mean(0)
    return (points/np.linalg.norm(points,axis=1).max()).astype('f')
if __name__=='__main__':
    path=sys.argv[1]
    names=sorted(n for n in zipfile.ZipFile(path).namelist() if n.startswith('ModelNet10/') and n.endswith('.off') and '/.' not in n)
    print(len(names),flush=True)
    assert len(names)==4899
    data=[]
    with ProcessPoolExecutor(4) as pool:
        for i,x in enumerate(pool.map(render,[(path,n) for n in names],chunksize=10)):
            data.append(x)
            if i%500==0: print(i,flush=True)
    np.savez(sys.argv[2] if len(sys.argv)>2 else 'clouds.npz',x=data,names=names)
