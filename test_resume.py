"""Offline CPU test. Interrupt just after the epoch-one atomic save, then compare to uninterrupted SGD."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import torch
import experiment as ex
from data import partitions
from controls import control

def main():
    torch.set_num_threads(2)
    args=SimpleNamespace(batch=4,points=48,device='cpu',suite='core',epochs=2,classes=3,lr=.02)
    x=torch.randn(21,48,3,generator=torch.Generator().manual_seed(91))
    y=torch.arange(3).repeat_interleave(7)
    mask=torch.arange(21)%7>=5
    t,v,e=partitions(y,mask)
    data=x,y,t,v,e
    cfg=ex.recipe('matched',args)
    meta={'name':'matched','recipe':cfg,'classes':args.classes}
    with TemporaryDirectory() as tmp:
        one=Path(tmp)/'one'
        two=Path(tmp)/'two'
        one.mkdir()
        two.mkdir()
        ex.train(one,cfg,meta,data,args,12)
        orig=ex.save
        def interrupt(file,obj):
            orig(file,obj)
            if file.name=='last.pt':raise InterruptedError()
        try:
            ex.save=interrupt
            ex.train(two,cfg,meta,data,args,12)
        except InterruptedError:pass
        finally:ex.save=orig
        assert (two/'last.pt').is_file() and not (two/'best.pt').exists()
        ex.train(two,cfg,meta,data,args,12)
        for key in ['last.pt','best.pt']:
            a,b=ex.read(one/key),ex.read(two/key)
            field='model' if key=='last.pt' else 'model_state_dict'
            for k,w in a[field].items():torch.testing.assert_close(w,b[field][k],rtol=0,atol=0)
        assert len(ex.read(two/'last.pt')['history'])==2
        print('PASS: uninterrupted and resumed CPU weights match exactly.')
        ex.save(two/'report.json',meta)
        control(two,*data,'cpu',4)
        ann=ex.recipe('ann',args)
        meta={'name':'ann','recipe':ann,'classes':args.classes}
        third=Path(tmp)/'ann';third.mkdir()
        ex.train(third,ann,meta,data,args,12)
        ex.save(third/'report.json',meta)
        control(third,*data,'cpu',4)
        print('PASS: continuous and binary spatial controls.')
if __name__=='__main__':main()

