"""Convert user-supplied data or download the Princeton ModelNet10 archive only on request."""
import argparse,hashlib,shutil,subprocess,sys,urllib.request,os
from pathlib import Path
import numpy as np

def verify(p):
    with open(p,'rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    if sha!='9d8679435fc07d1d26f13009878db164a7aa8ea5e7ea3c8880e42794b7307d51':
        raise ValueError('Archive differs from the measured ModelNet10 source. Check its provenance or download again.')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('kind',choices=['mesh10','text10','text40','scan15'])
    p.add_argument('--source',type=Path)
    p.add_argument('--download',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--variant',choices=['pb','standard'],default='pb')
    p.add_argument('--points',type=int,default=1024)
    a=p.parse_args()
    if a.out.suffix!='.npz' or a.out.exists():p.error('Choose a new .npz output')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.out.with_suffix('.partial.npz').resolve()
    if a.kind=='mesh10':
        if a.points!=1024:p.error('mesh10 generates a 1024-point cache')
        if a.download and a.source:p.error('choose --source or --download')
        src=a.source or a.out.parent/'ModelNet10.zip'
        if a.download and not src.exists():
            partial=src.with_suffix('.partial.zip')
            with urllib.request.urlopen('https://3dvision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip',timeout=240) as f,partial.open('wb') as g:
                shutil.copyfileobj(f,g)
            verify(partial);os.replace(partial,src)
        verify(src)
        subprocess.run([sys.executable,str(Path(__file__).with_name('mesh.py')),str(src.resolve()),str(tmp)],check=True)
    else:
        if a.download or a.source is None:p.error('Provide --source for the original dataset folder')
        if a.kind.startswith('text'):
            from data import load
            x,y,test=load(a.source,int(a.kind[-2:]),a.points)
            if x.shape[1]!=a.points:raise ValueError('Not enough points')
            np.savez(tmp,x=x.numpy(),y=y.numpy(),test=test.numpy())
        else:
            import h5py
            suffix='_objectdataset'+('_augmentedrot_scale75' if a.variant=='pb' else '')+'.h5'
            arrays=[];labels=[];splits=[]
            for split in ['training','test']:
                with h5py.File(a.source/(split+suffix),'r') as f:
                    x=np.array(f['data'][:,:a.points,:3],dtype='f')
                    if x.shape[1]!=a.points:raise ValueError('Not enough points')
                    x-=x.mean(1,keepdims=True)
                    x/=np.linalg.norm(x,axis=-1).max(1)[:,None,None].clip(min=1e-8)
                    labels.append(np.asarray(f['label']).reshape(-1).astype('int64'))
                    arrays.append(x);splits.append(np.full(len(x),split=='test'))
            np.savez(tmp,x=np.concatenate(arrays),y=np.concatenate(labels),test=np.concatenate(splits))
    os.replace(tmp,a.out)
    print(a.out,'ready')
if __name__=='__main__':main()
