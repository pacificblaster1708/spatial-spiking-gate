"""Check saved evidence without running a network or downloading meshes."""
from pathlib import Path
import numpy as np,json,hashlib
root=Path('results')
def read(name):return json.loads((root/name).read_text())
def verify():
    cfg=read('pilot/config.json')
    history=[json.loads(l) for l in (root/'pilot/history.jsonl').read_text().splitlines()]
    assert len(history)==cfg['epochs']
    print('Selected epoch',max(history,key=lambda x:x['val'])['epoch'])
    d=read('eval/report.json')
    s=np.load(root/'eval/scores.npz')
    assert d['validation_choice']==read('eval/locked.json')['choice']
    assert d['validation_choice']==max(d['validation'],key=lambda k:d['validation'][k]['correct'])
    y=s['labels']
    assert len(y)==908 and len(np.unique(s['ids']))==908
    base=s['native'].argmax(1)
    for m,x in d['test'].items():
        pred=s[m].argmax(1)
        assert (pred==y).sum()==x['correct']
        assert np.isclose((pred==y).mean()*100,x['oa'])
        p=d['paired'][m]
        assert (base!=pred).sum()==p['changed']
        assert ((base==y)&(pred!=y)).sum()==p['harmed']
        assert ((base!=y)&(pred==y)).sum()==p['fixed']
        print(m,x['correct'],round(x['oa'],3),p['fixed'],p['harmed'])
    for exp in ['blocks','direct','refresh']:
        meta=read(exp+'/partition.json')
        for part in ['val','test']:
            a=np.load(root/exp/(part+'.npz'))
            if part=='test':
                assert np.array_equal(a['labels'],y) and np.array_equal(a['ids'],s['ids'])
            else:
                assert not len(np.intersect1d(a['ids'],s['ids']))
            for key,entry in meta['scores'][part].items():
                i=int(key.startswith('joint'));k=int(key[5:] if i else key[4:])
                scores=a['logits'][:,:k,i].mean(1)
                assert (scores.argmax(1)==a['labels']).sum()==entry['correct']
                print(exp,part,key,entry['correct'],round(entry['oa'],3))
    subset=read('refresh/refresh.json')['ids']
    assert not len(np.intersect1d(subset,s['ids']))
    rr=np.load(root/'refit/scores.npz')
    assert np.array_equal(rr['labels'],y) and np.array_equal(rr['ids'],s['ids'])
    assert int((rr['refit'].argmax(1)==y).sum())==read('refit/report.json')['test']['correct']
    assert np.array_equal(rr['base'].argmax(1),np.load(root/'blocks/test.npz')['logits'][:,:,0].mean(1).argmax(1))
    print('Refit OA',100*(rr['refit'].argmax(1)==y).mean())
    q=read('group_latency.json')
    for k,t in q['ms'].items():
        assert np.allclose(np.percentile(t,[50,95]),q['summary'][k])
    for p in ['probe128.json','probe1024.json']:
        probe=read(p)
        for k,t in probe['ms'].items():
            assert np.allclose(np.percentile(t,[50,95]),probe['quantiles_ms'][k])
        assert all(0<=v<=cap for v,cap in probe['probes'])
        print(p,'latency, probe counts OK')
    if Path('SHA256SUMS').exists():
        for row in Path('SHA256SUMS').read_text().splitlines():
            sha,file=row.split('  ',1)
            assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==sha,file
    print('Checks passed.')
if __name__=='__main__':verify()
