"""Join disjoint seeds for analysis while preserving source machine information."""
import argparse,csv,json,shutil,subprocess,sys
from pathlib import Path
import numpy as np
from summarize import summarize,write

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('roots',nargs='+',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():p.error('Use a new directory for the analysis copy')
    if len(a.roots)<2:p.error('Pass two or more disjoint run directories')
    manifest=None
    arms=None
    configs={}
    entries={}
    origins=[]
    for root in a.roots:
        info=json.loads((root/'manifest.json').read_text())
        if info['purpose']!='research':p.error('Only research folders can be combined')
        if manifest is None:
            manifest=info
            with np.load(root/'splits.npz') as d:split={k:d[k] for k in ('train','val','test')}
        if info!=manifest:p.error('Code, cache or protocol mismatch at '+str(root))
        with np.load(root/'splits.npz') as d:
            if any(not np.array_equal(d[k],s) for k,s in split.items()):p.error('Different object splits')
        dirs=list(root.glob('seed_*'))
        if not dirs:p.error('No seed folders under '+str(root))
        for sub in sorted(dirs):
            if sub.name in entries:p.error('Duplicate '+sub.name+' across inputs')
            jobs={q.name for q in sub.iterdir() if q.is_dir()}
            if 'native' not in jobs:p.error('Every seed needs native')
            if arms is None:arms=jobs
            if jobs!=arms:p.error('Run the same set of arms on each GPU first')
            entries[sub.name]=sub
            for arm in sorted(jobs):
                src=sub/arm
                if not all((src/f).is_file() for f in ['report.json','config.json','machine.json','scores.npz']):
                    p.error('Incomplete arm at '+str(src))
                cfg=json.loads((src/'config.json').read_text())
                seed=cfg.pop('seed')
                if sub.name!='seed_'+str(seed):p.error('Mislabeled seed')
                if configs.setdefault(arm,cfg)!=cfg:p.error('Training settings differ for '+arm)
                gpu=json.loads((src/'machine.json').read_text()).get('gpu','cpu')
                origins.append(dict(seed=seed,training=arm,gpu=gpu))
    a.out.mkdir(parents=True)
    (a.out/'SUMMARY_ONLY').write_text('Analysis copy only. Resume using the original roots.\n')
    (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    np.savez(a.out/'splits.npz',**split)
    for name,sub in entries.items():
        for arm in arms:
            dest=a.out/name/arm
            dest.mkdir(parents=True)
            for f in ('report.json','scores.npz','machine.json','config.json','locked.json'):
                shutil.copy2(sub/arm/f,dest/f)
    write(a.out,'hardware',origins)
    summarize(a.out)
    keys={(str(o['seed']),o['training']):o['gpu'] for o in origins}
    for f in ('training','profiling'):
        with (a.out/(f+'.csv')).open(newline='') as h:
            rows=list(csv.DictReader(h))
        for row in rows:row['gpu']=keys[row['seed'],row['training']]
        write(a.out,f,rows)
    subprocess.run([sys.executable,str(Path(__file__).with_name('compare.py')),str(a.out)],check=True)
    print('Combined',len(entries),'seeds and',len(arms),'training configurations in',a.out)
if __name__=='__main__':main()

