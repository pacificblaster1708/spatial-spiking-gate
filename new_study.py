"""Run only the proposed training paths across the five classification and two dense tasks."""
import argparse,subprocess,sys
from pathlib import Path
from benchmark_data import ALL,CLASSIFY,check
from scoreboard import compare,history

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--gpu',choices=['a100','h100','auto'],default='auto')
    p.add_argument('--datasets',nargs='+',choices=ALL,default=list(ALL))
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--dense-batch',type=int,default=8)
    p.add_argument('--epochs',type=int,default=300)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds) or len(set(a.datasets))!=len(a.datasets):p.error('Duplicate task or seed')
    if min(a.batch,a.dense_batch)<2 or a.epochs<1:p.error('Invalid batch or epoch count')
    history()
    data=a.data.resolve()
    root=a.out.resolve()
    print(len(a.seeds)*len(a.datasets),'new fits. No historical baseline training.')
    if not a.dry_run:
        import torch
        if not torch.cuda.is_available():p.error('CUDA required for the study. Use --dry-run to see the plan.')
        name=torch.cuda.get_device_name(0)
        if a.gpu!='auto' and a.gpu not in name.lower():p.error('Selected device is '+name)
        print('GPU',name)
        check(data,a.datasets)
        root.mkdir(parents=True,exist_ok=True)
    def run(*args):
        cmd=[sys.executable,'-u',*map(str,args)]
        print(' '.join(cmd),flush=True)
        if a.dry_run:return
        with (root/'console.log').open('a',encoding='utf8') as h:
            h.write(' '.join(cmd)+'\n')
            with subprocess.Popen(cmd,cwd=Path(__file__).resolve().parent,stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,text=True,bufsize=1,errors='replace') as proc:
                for line in proc.stdout:
                    print(line,end='',flush=True)
                    h.write(line);h.flush()
                if proc.wait():raise SystemExit('Job failed. Check console.log. Repeat the same command after correcting the error.')
    # Finish one complete sweep before starting the next seed.
    for seed in a.seeds:
        for key in a.datasets:
            common=['--out',root/key,'--seeds',seed,'--epochs',a.epochs,'--device','cuda']
            if key in CLASSIFY:
                run('run.py','--data',data/(key+'.npz'),'--classes',{'m10':10,'m40':40}.get(key,15),
                    '--arms','matched','--batch',a.batch,'--eval-batch',8,*common)
            else:
                run('dense.py','--task',key,'--data',data/key,'--batch',a.dense_batch,*common)
            if not a.dry_run:compare([root],root/'summary')
if __name__=='__main__':main()
