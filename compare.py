"""Paired seed/object bootstrap versus dense native, plus separately labeled seed ensembles."""
import argparse, json, csv
from pathlib import Path
import numpy as np
from summarize import write

def interval(d,draws):
    # Reuse the same resampled object indices for every seed. Each object has one label.
    rng=np.random.default_rng(67)
    s,n=d.shape
    values=[]
    for first in range(0,draws,128):
        size=min(128,draws-first)
        seed_counts=rng.multinomial(s,[1/s]*s,size=size)
        per_object=seed_counts@d/s
        obj=rng.integers(n,size=(size,n))
        values.extend(np.take_along_axis(per_object,obj,axis=1).mean(1))
    return 100*np.quantile(values,[.025,.975])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--draws',type=int,default=10000)
    a=p.parse_args()
    raw={};table=[];ensembles=[]
    manifest=json.loads((a.root/'manifest.json').read_text())
    if manifest['purpose']=='preflight':raise ValueError('No test results in preflight')
    for f in sorted(a.root.glob('seed_*/*/report.json')):
        r=json.loads(f.read_text())
        ref=f.parents[1]/'native'/'scores.npz'
        if not ref.exists() or not (ref.parent/'report.json').is_file():continue
        with np.load(ref) as q:base=q['base'];ids=q['ids'];y=q['labels']
        with np.load(f.parent/'scores.npz') as q:
            assert np.array_equal(ids,q['ids']) and np.array_equal(y,q['labels'])
            for key in [*r['test'],'validation_choice']:
                z=q[r['choice'] if key=='validation_choice' else key]
                raw.setdefault((r['name'],key),[]).append((r['seed'],base,z,y,ids))
    if not raw:raise SystemExit('No complete paired jobs. Train native with matching seed(s) first.')
    for (name,key),group in raw.items():
        seeds,baseline,method,labels,idx=zip(*group)
        assert all(np.array_equal(k,idx[0]) for k in idx) and all(np.array_equal(k,labels[0]) for k in labels)
        b,m,y=np.stack(baseline),np.stack(method),labels[0]
        d=(m.argmax(2)==y).astype(float)-(b.argmax(2)==y).astype(float)
        lo,hi=interval(d,a.draws)
        row=dict(purpose=manifest['purpose'],training=name,inference=key,n_seeds=len(seeds),seeds=' '.join(map(str,seeds)))
        table.append(dict(**row,delta_pp=100*d.mean(),low=lo,high=hi,mean_fixed=(d>0).sum(1).mean(),mean_lost=(d<0).sum(1).mean()))
        if len(group)>1:
            ensembles.append(dict(**row,passes=len(group),native_oa=100*(b.mean(0).argmax(1)==y).mean(),
                                  method_oa=100*(m.mean(0).argmax(1)==y).mean()))
    write(a.root,'paired_ci',table)
    write(a.root,'seed_ensembles',ensembles)
    print('Paired rows',len(table),'ensembles',len(ensembles))
if __name__=='__main__':main()

