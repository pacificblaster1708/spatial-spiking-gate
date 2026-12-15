"""Fetch versioned benchmark inputs. Data stays on the training host."""
from pathlib import Path, PurePosixPath
import argparse, hashlib, json, os, shutil, subprocess, sys, tarfile, time, urllib.request, zipfile

CLASSIFY=('m10','m40','objbg','objonly','pb')
DENSE=('part','s3dis')
ALL=CLASSIFY+DENSE
HERE=Path(__file__).resolve().parent
HF='https://huggingface.co/datasets/'
MODEL=(HF+'Pointcept/modelnet40_normal_resampled-compressed/resolve/e8c65cbfb3a8f38d291f26144a3c2d0b5b429616/modelnet40_normal_resampled.tar.gz',
       1700496277,'51fdef7563cd4b6eeec4c59db2af3a862efd68a50c6908d2a2985410eb508168')
SCAN=('https://hkust-vgd.ust.hk/scanobjectnn/h5_files.zip',13099259542,None)
ROOM=(HF+'cminst/S3DIS/resolve/13c9e6c1ba5508228fe4329d3adfa1cbbc90f731/indoor3d_sem_seg_hdf5_data.zip',
      1679781976,'011733b5583fae920d75979598f67ea5dafcdf60362519355798d443e13e2e96')
PART=HF+'larryshaw0079/ShapeNetPart/resolve/005709c8d65118ac332bafcf511a91ff339d57ff/'
PARTS=json.loads((HERE/'part_files.json').read_text())
# Contiguous IDs audited against the official ModelNet10 train/test OFF file names.
MN10={'bathtub':(106,156),'bed':(515,615),'chair':(889,989),'desk':(200,286),'dresser':(200,286),
      'monitor':(465,565),'night_stand':(200,286),'sofa':(680,780),'table':(392,492),'toilet':(344,444)}
SCANS={'objbg':('main_split','standard'),'objonly':('main_split_nobg','standard'),'pb':('main_split','pb')}

def fingerprint(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def valid(path,n,sha):
    return path.is_file() and path.stat().st_size==n and (not sha or fingerprint(path)==sha)

def fetch(directory,url,n,sha):
    directory.mkdir(parents=True,exist_ok=True)
    target=directory/url.rsplit('/',1)[1]
    if target.exists():
        if valid(target,n,sha):return target
        raise ValueError('Unexpected data at '+str(target)+'. Preserve it and choose a new cache.')
    tmp=target.with_suffix(target.suffix+'.partial')
    for attempt in range(5):
        offset=tmp.stat().st_size if tmp.exists() else 0
        if offset==n:break
        try:
            print('Downloading',target.name,'at',offset,'of',n,'bytes',flush=True)
            req=urllib.request.Request(url,headers={'Range':f'bytes={offset}-','Accept-Encoding':'identity'})
            with urllib.request.urlopen(req,timeout=180) as src:
                if src.status==206:
                    if not src.headers.get('Content-Range','').startswith(f'bytes {offset}-'):raise ValueError('Bad range response')
                elif src.status==200:offset=0
                else:raise ValueError('Unexpected HTTP status')
                with tmp.open('ab' if offset else 'wb') as dst:
                    while block:=src.read(4*1024*1024):
                        dst.write(block)
                        if dst.tell()>n:raise ValueError('Archive size changed')
                        if dst.tell()%(256*1024**2)<len(block):print(target.name,round(100*dst.tell()/n,1),'%',flush=True)
            if tmp.stat().st_size==n:break
        except (OSError,EOFError) as err:
            print('Retry',attempt+1,type(err).__name__,flush=True)
            if attempt==4:raise
            time.sleep(2**attempt)
    if not valid(tmp,n,sha):raise ValueError('Incomplete download or checksum mismatch at '+str(tmp))
    os.replace(tmp,target)
    return target

def member(reader,path,size):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.stat().st_size==size:return
    temp=path.with_suffix(path.suffix+'.partial')
    with temp.open('wb') as dst:shutil.copyfileobj(reader,dst,length=1024*1024)
    if temp.stat().st_size!=size:raise ValueError('Incomplete member '+str(path))
    os.replace(temp,path)

def unzip(path,target,select):
    with zipfile.ZipFile(path) as src:
        for item in src.infolist():
            p=PurePosixPath(item.filename)
            if item.is_dir() or '..' in p.parts or p.is_absolute() or '__MACOSX' in p.parts:continue
            rel=select(p)
            if rel is None:continue
            dest=(target/rel).resolve()
            if not dest.is_relative_to(target.resolve()):raise ValueError(item.filename)
            with src.open(item) as reader:member(reader,dest,item.file_size)

def unpack_model(path,target):
    if (target/'.extracted').exists():return
    with tarfile.open(path,'r|gz') as src:
        for item in src:
            p=PurePosixPath(item.name)
            if not item.isfile() or p.suffix!='.txt' or '..' in p.parts or p.is_absolute():continue
            if not all(c.isascii() and (c.isalnum() or c in '_.') for c in p.name):continue
            if p.name.startswith('modelnet') and p.name.endswith(('_train.txt','_test.txt','_shape_names.txt')):out=target/p.name
            else:
                cat=p.stem.rsplit('_',1)[0]
                if not cat or cat[0]=='.' or p.parent.name!=cat:continue
                out=target/cat/p.name
            with src.extractfile(item) as reader:member(reader,out,item.size)
    if not (target/'chair/chair_0001.txt').exists():raise ValueError('Unexpected ModelNet layout')
    (target/'.extracted').touch()

def write_m10_lists(folder):
    def put(key,ids):
        p=folder/('modelnet10_'+key+'.txt')
        rows=list(ids)
        if p.is_file():
            old=p.read_text().split()
            if len(old)!=len(rows) or set(old)!=set(rows):raise ValueError('Unexpected ModelNet10 split in '+str(p))
        else:p.write_text('\n'.join(rows)+'\n')
    put('shape_names',MN10)
    for split in ('train','test'):
        put(split,(f'{cat}_{i:04d}' for cat,(end,total) in MN10.items()
                   for i in (range(1,end+1) if split=='train' else range(end+1,total+1))))

def convert(kind,src,dst,*args):
    print('Converting',src,'to',dst,flush=True)
    subprocess.run([sys.executable,str(HERE/'prepare.py'),kind,'--source',str(src),'--out',str(dst),*args],check=True)

def prepare(root,names):
    root.mkdir(exist_ok=True,parents=True)
    raw=root/'raw'
    pending=[key for key in names if key in CLASSIFY and not (root/(key+'.npz')).exists()]
    needed=set(pending)
    if needed.intersection(['m10','m40']):
        folder=raw/'modelnet40_normal_resampled'
        if not (folder/'chair/chair_0001.txt').exists() or not (folder/'modelnet40_train.txt').exists():
            unpack_model(fetch(raw,*MODEL),folder)
        for key in ['m10','m40']:
            if key not in needed:continue
            if key=='m10':write_m10_lists(folder)
            convert('text'+key[1:],folder,root/(key+'.npz'))
    if needed.intersection(SCANS):
        required=set()
        for key,(folder,variant) in SCANS.items():
            if key in needed:
                suffix='_objectdataset'+('_augmentedrot_scale75' if variant=='pb' else '')+'.h5'
                required.update('h5_files/'+folder+'/'+s+suffix for s in ('training','test'))
        if any(not (raw/q).is_file() for q in required):
            unzip(fetch(raw,*SCAN),raw,lambda p:p.as_posix() if p.as_posix() in required else None)
        for key,(folder,variant) in SCANS.items():
            if key in needed:convert('scan15',raw/'h5_files'/folder,root/(key+'.npz'),'--variant',variant)
    if 'part' in names:
        for name,(n,sha) in PARTS.items():fetch(root/'part',PART+name,n,sha)
    if 's3dis' in names:
        folder=root/'s3dis'
        def isroom(p):
            return p.name if p.name in ['room_filelist.txt','all_files.txt'] or (p.name.startswith('ply_data_all_') and p.name.endswith('.h5')) else None
        if not (folder/'all_files.txt').exists() or not (folder/'room_filelist.txt').exists() or any(
                not (folder/Path(name).name).exists() for name in (folder/'all_files.txt').read_text().split()):
            unzip(fetch(raw,*ROOM),folder,isroom)
    check(root,names)

def check(root,names):
    import numpy as np
    for k in names:
        if k in CLASSIFY:
            with np.load(root/(k+'.npz'),allow_pickle=False) as d:
                if 'names' in d:raise ValueError('Use the resampled text protocol for the historical comparisons')
                x,y,m=d['x'],d['y'],d['test'].astype(bool)
                C={'m10':10,'m40':40}.get(k,15)
                if x.shape!=(len(y),1024,3) or m.shape!=y.shape or not np.isfinite(x).all():raise ValueError(k)
                if not all(set(y[ix])==set(range(C)) for ix in (m,~m)):raise ValueError('Check class labels for '+k)
                if k in ('m10','m40') and (len(y),int(m.sum()))!={'m10':(4899,908),'m40':(12311,2468)}[k]:
                    raise ValueError('Unexpected ModelNet split '+k)
                print(k,len(y),'rows',int(m.sum()),'test')
        else:
            import h5py
            src=root/k
            nameset=list(PARTS) if k=='part' else [Path(v).name for v in (src/'all_files.txt').read_text().split()]
            count=0
            for name in nameset:
                with h5py.File(src/name,'r') as h:
                    if 'label' not in h or h['data'].ndim!=3:raise ValueError(name)
                    if k=='part' and not ('seg' in h or 'pid' in h):raise ValueError('No parts in '+name)
                    if k=='s3dis' and h['data'].shape[-1]!=9:raise ValueError('Expected nine S3DIS channels')
                    count+=len(h['data'])
            if k=='s3dis' and count!=len((src/'room_filelist.txt').read_text().split()):raise ValueError('Block count mismatch')
            print(k,count,'examples in',len(nameset),'files')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('data'))
    p.add_argument('--datasets',nargs='+',choices=ALL,default=list(ALL))
    p.add_argument('--check-only',action='store_true')
    p.add_argument('--links',action='store_true')
    a=p.parse_args()
    if a.links:
        for url in [MODEL[0],SCAN[0],ROOM[0]]+[PART+k for k in PARTS]:print(url)
        return
    (check if a.check_only else prepare)(a.root,a.datasets)
if __name__=='__main__':main()
