"""Run independent full-size training jobs one at a time. No test-set checkpoint selection."""
from pathlib import Path
import argparse,json,subprocess,sys,statistics

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--classes',type=int,default=40)
    p.add_argument('--device',default='cuda')
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    p.add_argument('--epochs',type=int,default=300)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--points',type=int,default=1024)
    p.add_argument('--plan',choices=['main','routing','time','sensitivity'],default='main')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    plans={
      'main':{'original':'--mode native','factored':'--mode factor','matched':'--kind matched',
              'consistency':'--kind matched --consistency 0.2','spatial':'--mode spatial --kind matched'},
      'routing':{r:'--steps 1 --route '+r for r in ['first','uniform','argmax','max']},
      'time':{'T1':'--steps 1','T4':'--steps 4','matched':'--kind matched',
              'constant1':'--steps 1 --alpha 0','constant4':'--steps 4 --alpha 0'},
      'sensitivity':{'k10':'--k 10','k20':'--k 20','k40':'--k 40','leak':'--decay 0.8','xyz':'--graph xyz'}}
    def call(script,*args):
        cmd=[sys.executable,script]+list(map(str,args))
        print(subprocess.list2cmdline(cmd),flush=True)
        if not a.dry_run:subprocess.run(cmd,check=True)
    root=Path(a.out)/a.plan
    for key,flags in plans[a.plan].items():
        scores=[]
        for seed in a.seeds:
            path=root/key/str(seed)
            common=['--data',a.data,'--classes',a.classes,'--points',a.points,'--device',a.device]
            if not (path/'done.json').exists():
                call('train.py',*common,'--out',path,'--seed',seed,'--epochs',a.epochs,'--batch',a.batch,*flags.split())
                if not a.dry_run:(path/'done.json').write_text('true')
            if a.dry_run:continue
            if a.plan=='main':
                if not (path/'evaluation'/'scores.npz').exists():
                    call('evaluate.py',*common,'--weights',path/'best.pt','--out',path/'evaluation',
                         '--reference','--batch',max(1,a.batch//2))
                report=json.loads((path/'evaluation'/'report.json').read_text())
                scores.append({name:d['oa'] for name,d in report['test'].items()})
            else:
                # Keep ablation screening on validation. Use the same decision
                # rule as training, including decay, graph choice and threshold.
                rows=[json.loads(s) for s in (path/'history.jsonl').read_text().splitlines()]
                scores.append({'best_validation':100*max(r['val'] for r in rows)})
        if scores:
            summary={k:dict(mean=statistics.mean(row[k] for row in scores),
                     sd=statistics.stdev(row[k] for row in scores) if len(scores)>1 else None) for k in scores[0]}
            (root/key/'summary.json').write_text(json.dumps(dict(seed_order=a.seeds,runs=scores,summary=summary),indent=2))
if __name__=='__main__':main()
