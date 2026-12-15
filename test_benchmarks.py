"""Offline integration checks. Every file and score created here is synthetic and temporary."""
import contextlib,io,json,sys,tempfile
from pathlib import Path
import h5py,numpy as np,torch
import benchmark_data as bd
import dense,scoreboard,new_study
from types import SimpleNamespace

def main():
    rng=np.random.default_rng(9)
    torch.set_num_threads(2)
    torch.manual_seed(44)
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        bd.write_m10_lists(root)
        assert len((root/'modelnet10_train.txt').read_text().split())==3991
        assert len((root/'modelnet10_test.txt').read_text().split())==908
        for k in ['part','s3dis']:(root/k).mkdir()
        for f in bd.PARTS:
            with h5py.File(root/'part'/f,'w') as h:
                h['data']=rng.normal(size=(2,2048,3)).astype('f')
                h['label']=np.zeros((2,1),np.int64)
                h['seg']=rng.integers(0,4,(2,2048))
        folder=root/'s3dis'
        (folder/'all_files.txt').write_text('indoor3d_sem_seg_hdf5_data/ply_data_all_0.h5\n')
        (folder/'room_filelist.txt').write_text('Area_1_hall_1\nArea_2_room_3\nArea_3_hall_2\nArea_5_office_1\n')
        with h5py.File(folder/'ply_data_all_0.h5','w') as h:
            h['data']=rng.normal(size=(4,4096,9)).astype('f')
            h['label']=rng.integers(0,13,(4,4096))
        bd.check(root,bd.DENSE)
        for k in bd.DENSE:
            data=dense.load_dense(root/k,k)
            if k=='s3dis':assert data[3].tolist()[-1]==2 and int((data[3]==2).sum())==1
            pred=data[1].numpy()
            perfect=dense.metrics(k,pred,pred,data[2].numpy())
            assert perfect.get('instance_miou',perfect.get('miou'))==100
            net=dense.SpatialSegmentation(k)
            z=net(data[0][:2,:48],data[2][:2])
            torch.nn.functional.cross_entropy(z,data[1][:2,:48].long()).backward()
            w=net.graph.model.conv1[0].conv.weight
            assert w.grad is not None and torch.isfinite(w.grad).all() and w.grad.abs().sum()>0
            res=dense.evaluate(net,data[0],data[1],data[2],torch.tensor([0]),
                SimpleNamespace(batch=1,device='cpu',task=k),2048 if k=='part' else 1024)
            if k=='s3dis':assert res['points']==4096
            print(k,'passed graph gradient and full-size evaluation checks')
        for k in ('objbg','objonly','pb'):
            folder,variant=bd.SCANS[k]
            h5=root/'raw'/'h5_files'/folder
            h5.mkdir(exist_ok=True,parents=True)
            for s in ['training','test']:
                with h5py.File(h5/(s+'_objectdataset'+('_augmentedrot_scale75' if variant=='pb' else '')+'.h5'),'w') as h:
                    h['data']=rng.normal(size=(15,1024,3)).astype('f')
                    h['label']=np.arange(15).reshape(-1,1)
        bd.prepare(root,['objbg','objonly','pb'])
        for seed in [0,1]:
            out=root/str(seed)
            for task in bd.ALL:
                job=out/task/('seed_'+str(seed))
                if task in bd.CLASSIFY:
                    job=job/'matched'
                    report=dict(name='matched',recipe={'points':1024},epochs=1,lr=.1,test={'joint':{'oa':95.}})
                else:
                    report=dict(task=task,purpose='research',dataset_sha256='fixture',points=2048,batch=2,epochs=1,
                        code={},gpu='fixture',test={'miou':50.,'oa':81.,'instance_miou':85.,'class_miou':80.})
                job.mkdir(parents=True)
                (job/'report.json').write_text(json.dumps(dict(**report,seed=seed)))
                (job/'machine.json').write_text('{}')
                (out/task/'manifest.json').write_text(json.dumps(dict(purpose='research')))
        scoreboard.compare([root/'0',root/'1'],root/'summary')
        assert 'm10,graph_t4,94.93,2,0 1,95.0,0.0,0.07' in (root/'summary'/'historical_gaps.csv').read_text()
        old=sys.argv
        try:
            sys.argv=['new_study.py','--out',td,'--dry-run']
            with contextlib.redirect_stdout(io.StringIO()) as out:new_study.main()
            plan=out.getvalue()
            assert plan.count('--arms matched')==15 and plan.count('dense.py')==6 and '--arms native' not in plan
        finally:sys.argv=old
        print('PASS: seven benchmark settings, 21 new fits, zero historical fits.')
if __name__=='__main__':main()
