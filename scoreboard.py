"""Summarize the new tasks without turning historical point estimates into observations."""
from pathlib import Path
import csv,json,statistics,argparse
from benchmark_data import CLASSIFY,DENSE,ALL

def history():
    with Path(__file__).with_name('historical.csv').open(newline='') as f:
        rows=list(csv.DictReader(f))
    assert all(None not in r and r['origin'] and r['id'] for r in rows)
    return {r['id']:r for r in rows}

def compare(roots,out):
    old=history()
    results={}
    allrows=[];settings={}
    for root in roots:
        for key in ALL:
            base=root/key
            if not base.exists():continue
            if key in CLASSIFY:
                manifest=json.loads((base/'manifest.json').read_text())
                if manifest['purpose']!='research':raise ValueError('Synthetic scores are excluded')
                jobs=base.glob('seed_*/matched/report.json')
            else:jobs=base.glob('seed_*/report.json')
            for f in sorted(jobs):
                r=json.loads(f.read_text())
                if key in DENSE:
                    if r['purpose']!='research' or key!=r['task']:raise ValueError('Expected a real dense job')
                    scores={'part_class_miou':r['test']['class_miou'],'part_instance_miou':r['test']['instance_miou']} if key=='part' else {
                        's3dis_miou':r['test']['miou'],'s3dis_oa':r['test']['oa']}
                    cfg=(r['dataset_sha256'],r['points'],r['batch'],r['epochs'],r['code'])
                    hardware=r['gpu']
                else:
                    if r['name']!='matched' or r['recipe']['points']!=1024:raise ValueError(f)
                    scores={key:r['test']['joint']['oa']}
                    cfg=(manifest,r['recipe'],r['epochs'],r['lr'])
                    hardware=json.loads((f.parent/'machine.json').read_text()).get('gpu','cpu')
                if settings.setdefault(key,cfg)!=cfg:raise ValueError('Input or configuration mismatch '+key)
                for col,z in scores.items():
                    vals=results.setdefault(col,{})
                    if r['seed'] in vals:raise ValueError('Repeated seed '+str(r['seed'])+' for '+key)
                    vals[r['seed']]=z
                    primary='views' if key=='s3dis' else 'graph_t4'
                    prior=float(old[primary][col])
                    allrows.append(dict(task=key,metric=col,seed=r['seed'],gpu=hardware,score_pct=z,
                        reference=primary,reported_pct=prior,difference_pp=round(z-prior,6)))
    if not allrows:raise ValueError('No completed new-method runs found.')
    table=[]
    for col,values in results.items():
        mean=statistics.mean(values.values())
        for ident in ['graph_t4','graph_t1','graph_rt4','views']:
            if not old[ident].get(col):continue
            ref=float(old[ident][col])
            table.append(dict(metric=col,reference=ident,reported_pct=ref,n_seeds=len(values),
                          seeds=' '.join(map(str,sorted(values))),new_mean_pct=mean,
                          new_sd=statistics.stdev(values.values()) if len(values)>1 else '',
                          difference_pp=round(mean-ref,6),comparison='descriptive, separate protocols'))
    out.mkdir(parents=True,exist_ok=True)
    for file,rows in [('new_results.csv',allrows),('historical_gaps.csv',table)]:
        with (out/file).open('w',newline='') as h:
            writer=csv.DictWriter(h,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print('Completed measurements',len(allrows),'in',out)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('roots',nargs='+',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    compare(args.roots,args.out)
