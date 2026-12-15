"""One-command, sequential launcher for a single GPU. All commands are printed and logged."""
import argparse, os, subprocess,sys, json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--classes',type=int,choices=[10,15,40],default=10)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--suite',choices=['first','core','accuracy','all'],default='all')
    p.add_argument('--gpu',choices=['auto','a100','h100'],default='auto',help='verify the selected GPU family')
    p.add_argument('--seeds',nargs='+',type=int,help='defaults to 0 for first, otherwise 0 1 2')
    p.add_argument('--epochs',type=int,default=300)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--eval-batch',type=int,default=8)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--energy',action='store_true',help='optional NVML counter measurement after all other runs')
    p.add_argument('--skip-checks',action='store_true',help='skip audit, smoke and memory preflight')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    if a.seeds is None:a.seeds=[0] if a.suite=='first' else [0,1,2]
    if a.suite=='first' and a.energy:p.error('Run energy measurements with core, accuracy or all')
    root=a.out.resolve()
    data=a.data.resolve()
    if not a.dry_run:
        if not data.is_file():p.error('Prepare the dataset first. See README.md.')
        import torch
        if not torch.cuda.is_available():p.error('No CUDA GPU available. Check the driver and PyTorch environment.')
        gpu=torch.cuda.get_device_properties(0)
        if a.gpu!='auto' and a.gpu not in gpu.name.lower():
            p.error('Visible GPU 0 is '+gpu.name+'. Set CUDA_VISIBLE_DEVICES before launching.')
        print('Using',gpu.name,round(gpu.total_memory/2**30,2),'GiB',torch.__version__,flush=True)
        if (root/'SUMMARY_ONLY').exists():p.error('Select a training directory, not a combined report.')
        root.mkdir(parents=True,exist_ok=True)
    def run(*args,done=None):
        cmd=[sys.executable,'-u',*map(str,args)]
        print(' '.join(cmd),flush=True)
        if a.dry_run:return
        if done is not None and done.is_file():
            print('Already done',done)
            return
        with (root/'console.log').open('a',encoding='utf8') as log:
            log.write(' '.join(cmd)+'\n')
            with subprocess.Popen(cmd,cwd=Path(__file__).resolve().parent,stdout=subprocess.PIPE,
                 stderr=subprocess.STDOUT,text=True,bufsize=1,errors='replace') as proc:
                for line in proc.stdout:
                    print(line,end='',flush=True)
                    log.write(line);log.flush()
                if proc.wait():raise SystemExit('Step failed. See '+str(root/'console.log')+'. Correct it and repeat this command.')
    common=['--classes',a.classes,'--batch',a.batch,'--eval-batch',a.eval_batch,'--threads',a.threads,'--device','cuda']
    if not a.skip_checks:
        run('audit.py')
        run('checks.py')
        planned={'first':['native'],'core':['native','factor','matched'],
                 'accuracy':['native','factor','matched','spatial','consistency','blocks']}
        subset=['--arms',*planned[a.suite]] if a.suite in planned else []
        run('run.py','--suite','smoke','--out',root/'checks'/'smoke','--device','cuda',*subset)
        run('run.py','--suite','preflight','--out',root/'checks'/'preflight',*common,*subset)
    if a.suite=='first':
        run('run.py','--arms','native','--out',root,'--data',data,'--epochs',a.epochs,'--seeds',*a.seeds,*common)
        run('compare.py',root)
        print('Native checkpoint and same-weight comparisons in',root)
        return
    # Complete the primary comparison at every seed before the long sensitivity grid.
    for suite in ['core']+([] if a.suite=='core' else [a.suite]):
        run('run.py','--suite',suite,'--out',root,'--data',data,'--epochs',a.epochs,'--seeds',*a.seeds,*common)
        run('compare.py',root)
    run('controls.py','--root',root,'--data',data,'--batch',a.eval_batch,'--threads',a.threads)
    datasets=['--classes',a.classes,'--data',data]
    for seed in a.seeds:
        where=root/('seed_'+str(seed))
        native=where/'native'
        ref=['--weights',native/'best.pt','--joint',native/'joint.pt',*datasets]
        run('diagnostics.py',*ref,'--samples',48,'--trials',30,'--device','cuda','--out',native/'probes.json',
            done=native/'probes.json')
        if a.suite!='core':
            blocks=where/'blocks'
            bn=blocks/'refresh'
            run('refresh.py',*datasets,'--weights',blocks/'best.pt','--device','cuda','--out',bn,done=bn/'refreshed.pt')
            run('partitions_eval.py',*datasets,'--weights',bn/'refreshed.pt','--joint',blocks/'joint.pt',
                '--block',1024,'--blocks',1,'--out',bn,'--device','cuda',done=bn/'partition.json')
    if a.energy:
        for seed in a.seeds:
            native=root/('seed_'+str(seed))/'native'
            run('gpu_meter.py',*datasets,'--weights',native/'best.pt','--joint',native/'joint.pt',
                '--batch',a.eval_batch,'--out',native/'energy.json',done=native/'energy.json')
    if not a.dry_run:print('Completed. Reports in',root)
if __name__=='__main__':main()

