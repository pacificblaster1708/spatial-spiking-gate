"""Combine all completed jobs. All test rows are descriptive. Locking uses validation only."""
import argparse, csv, json
from pathlib import Path
import numpy as np

def write(root,name,rows):
    if not rows:return
    with (root/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def summarize(root):
    rows=[];runs=[];timing=[];grouped={};accuracy=[];paired=[];classes=[]
    purpose=json.loads((root/'manifest.json').read_text())['purpose']
    for f in sorted(root.glob('seed_*/*/report.json')):
        r=json.loads(f.read_text())
        tag=dict(purpose=purpose,seed=r['seed'],training=r['name'])
        runs.append(dict(**tag,best_epoch=r['epoch'],best_val=r['val_oa'],training_seconds=r['train_s'],peak_bytes=r['train_peak_bytes']))
        for rec in r.get('timing',[]):
            rec.pop('samples_ms')
            timing.append(dict(**tag,**rec))
        if not r.get('test'):continue
        ref=f.parents[1]/'native'/'scores.npz'
        base=None
        if ref.is_file() and (ref.parent/'report.json').is_file():
            with np.load(ref) as q:base=q['base'].argmax(1);ids=q['ids'];labels=q['labels']
        with np.load(f.parent/'scores.npz') as q:
            y=q['labels']
            if base is not None and (not np.array_equal(q['ids'],ids) or not np.array_equal(y,labels)):
                raise RuntimeError('Mismatched tests')
            for name,m in r['test'].items():
                lo,hi=m.pop('ci95')
                locked=name==r['choice']
                line=dict(**tag,inference=name,locked=locked,**m,ci_low=lo,ci_high=hi)
                rows.append(line)
                grouped.setdefault((r['name'],name),[]).append(m['oa'])
                if locked:
                    accuracy.append(line)
                    grouped.setdefault((r['name'],'validation_choice'),[]).append(m['oa'])
                pred=q[name].argmax(1)
                if base is not None:
                    fixed=(base!=y)&(pred==y);lost=(base==y)&(pred!=y)
                    paired.append(dict(**tag,inference=name,fixed=int(fixed.sum()),harmed=int(lost.sum()),
                       delta_pp=100*(fixed.mean()-lost.mean()),changed=int((base!=pred).sum()),n=len(y)))
                for k in np.unique(y):
                    idx=y==k
                    classes.append(dict(**tag,inference=name,label=k,objects=int(idx.sum()),correct=int((pred[idx]==k).sum()),
                        accuracy=100*np.mean(pred[idx]==k)))
    write(root,'training',runs)
    write(root,'scores',rows)
    write(root,'validation_choices',accuracy)
    write(root,'profiling',timing)
    write(root,'vs_native',paired)
    write(root,'per_class',classes)
    write(root,'across_seeds',[dict(purpose=purpose,training=k[0],inference=k[1],completed=len(v),mean_oa=np.mean(v),
                    sample_sd=np.std(v,ddof=1) if len(v)>1 else '') for k,v in sorted(grouped.items())])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    summarize(p.parse_args().root)

