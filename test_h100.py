"""Study coverage, paired statistics and failure behavior. Uses no benchmark downloads."""
from pathlib import Path
from contextlib import redirect_stdout
import itertools
import io
import tempfile
import unittest

import numpy as np
import h100_suite as master
from review_audit import validate_npz
from review_tables import sign_pvalue,holm,dense_interval,room_score,room_confusion,shape_scores


class Study(unittest.TestCase):
    def test_schedule(self):
        master.verify_lists()
        full=master.parse([])
        self.assertEqual(full.mode,"full")
        self.assertEqual(master.plan(full),master.plan(master.parse(["resume"])))
        jobs=master.plan(full)
        self.assertEqual(jobs[:3],[("core","objbg",s) for s in range(3)])
        self.assertEqual(len(jobs),len(set(jobs)))
        rows=list(master.expected(full))
        self.assertEqual(len(rows),len(set(rows)))
        self.assertEqual(len(rows),15*(1+1+1+22+34+34)+45+36)
        self.assertEqual(sum(j[0]=="profile" for j in jobs),5)
        self.assertEqual(sum(j[0]=="sampling" for j in jobs),9)
        self.assertEqual(sum(j[0]=="dense" for j in jobs),6)
        self.assertEqual(master.scope(master.CLS+master.SEG),dict(native=15,
                  additional_preprocessing=36,holdout_controls=495,dense=36,
                  refits=15,stress_cells=510,order_and_size_cells=285))
        self.assertEqual(set(master.plan(master.parse(["main"]))),{j for j in jobs if j[0] in master.STAGES})
        self.assertEqual(master.plan(master.parse(["first"])),[("core","objbg",0)])
        self.assertEqual(master.plan(master.parse(["full","--datasets","part"])),
                        [("dense","part",s) for s in range(3)])
        self.assertEqual(len(master.plan(master.parse(["check"]))),7)
        self.assertEqual(len(master.sample_names("pb",2)),5)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(master.main(["plan"]),0)

    def test_partial(self):
        with tempfile.TemporaryDirectory() as folder,redirect_stdout(io.StringIO()):
            a=master.parse(["status","--datasets","objbg","--evidence",folder,
                            "--reports",str(Path(folder)/"reports")])
            rows=master.status(a)
            self.assertTrue(all(r["state"]=="missing" for r in rows))
            key,s,stage,arm,path,parts=next(master.expected(a))
            root=a.evidence/path
            (root/"pair").mkdir(parents=True)
            for part in parts:
                (root/part).write_text("x")
            self.assertEqual(master.status(a)[0]["state"],"present")
            self.assertEqual(master.status(a,deep=True)[0]["state"],"invalid")
            (root/"clean.npz").unlink()
            self.assertEqual(master.status(a)[0]["state"],"missing")

    def test_invalid_predictions(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Path(folder)/"x.npz"
            ids=np.arange(3)
            np.savez(f,ids=ids,labels=ids,z=np.eye(3))
            validate_npz(f,(ids,ids),3,["z"])
            with self.assertRaises(ValueError):
                validate_npz(f,(ids[::-1],ids),3)
            with self.assertRaises(ValueError):
                validate_npz(f,(ids,ids),3,["missing"])
            np.savez(f,ids=ids,labels=ids,z=np.full((3,3),np.nan))
            with self.assertRaises(ValueError):
                validate_npz(f,(ids,ids),3)

    def test_exact_row_swap(self):
        x=np.array([[1,-1,1,0,0,1],[1,1,1,0,-1,1],[1,1,0,-1,0,0]])
        values=np.array(list(itertools.product([-1,1],repeat=x.shape[1])))@x.sum(0)
        self.assertAlmostEqual(sign_pvalue(x),np.mean(np.abs(values)>=abs(x.sum())))
        self.assertAlmostEqual(sign_pvalue(np.zeros((3,7))),1)
        np.testing.assert_allclose(holm([.01,.001,.003],4),[.02,.004,.009])
        with self.assertRaises(ValueError):
            holm([.3,.6],1)

    def test_pairing_units(self):
        labels=np.array([[0,0,1],[1,0,0],[1,1,1]])
        rec=dict(labels=labels,pred=labels,categories=np.zeros(3,dtype=int))
        self.assertTrue(np.all(shape_scores(rec)==100.))
        ids=np.array([0,0,1])
        mat=room_confusion(rec,ids)
        self.assertEqual(mat.shape,(2,13,13))
        self.assertTrue(np.all(room_score(mat)==100.))
        for task,base in [("part",np.array([[18,21,66],[28,61,5]])),
                          ("s3dis",np.stack([mat,mat]))]:
            rows=list(dense_interval(task,base,base,ids,draws=31))
            for r in rows:
                self.assertEqual(r["lo"],0.)
                self.assertEqual(r["hi"],0.)
                self.assertEqual(r["units"],3 if task=="part" else 2)
        other=mat.copy()
        other[:,0,1]+=other[:,0,0]
        other[:,0,0]=0
        row=list(dense_interval("s3dis",mat[None],other[None],None,draws=64))
        self.assertAlmostEqual(row[1]["delta_pp"],-100*4/9)


class Parallel(unittest.TestCase):
    def test_gpu_masks(self):
        from h100_parallel import devices
        from types import SimpleNamespace
        fake=SimpleNamespace(device_count=lambda:4,get_device_name=lambda i:"H100")
        self.assertEqual(devices(2,fake,{}),["0","1"])
        self.assertEqual(devices(2,fake,{"CUDA_VISIBLE_DEVICES":"3, 1,6,2"}),["3","1"])
        self.assertEqual(devices(2,fake,{"CUDA_VISIBLE_DEVICES":"GPU-ab,GPU-cd"}),["GPU-ab","GPU-cd"])
        for n,ids in ((5,"0,1,2,3"),(2,"1,1"),(2,""),(2,"2"),(2,"-1,3")):
            with self.assertRaises(SystemExit):
                devices(n,fake,{"CUDA_VISIBLE_DEVICES":ids})
        fake.get_device_name=lambda i:["H100","A100"][i]
        with self.assertRaises(SystemExit):
            devices(2,fake,{})

    def test_complete_parallel_schedule(self):
        import h100_parallel as q
        a=master.parse(["full","--gpus","8","--energy"])
        jobs=master.plan(a)
        deps=q.graph(jobs,True)
        self.assertEqual(len(deps),642)
        self.assertEqual(len(q.graph(jobs,False)),627)
        self.assertEqual(q.graph(master.plan(master.parse(["resume"])),True),deps)
        self.assertEqual(len([j for j in deps if j[0].startswith("arm.")]),495)
        self.assertEqual(len([j for j in deps if j[0].startswith("dense.")]),36)
        for k in master.CLS:
            self.assertEqual(deps["profile",k,-1],{("core",k,s) for s in master.SEEDS})
            for s in master.SEEDS:
                self.assertEqual(deps["core",k,s],{("prepare",k,-1)})
                self.assertEqual(deps["meter",k,s],{("arm."+v,k,s) for v in q.METER_ARMS})
                for v in master.STANDARD+master.EXTENDED:
                    self.assertEqual(deps["arm."+v,k,s],{("holdout",k,s)})
        self.assertEqual(q.resource(("prepare","m10",-1)),q.resource(("prepare","m40",-1)))
        self.assertEqual(q.resource(("stress","m10",0)),q.resource(("mechanism","m10",0)))
        for job in deps:
            child=master.parse(q.command(a,job)[3:])
            self.assertEqual(child.job,[job[0],job[1],str(job[2])])
            self.assertEqual(child.offline,job[0]!="prepare")
            self.assertEqual(child.gpus,1)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(master.main(["plan","--gpus","4"]),0)

    def test_parallel_queue(self):
        """Simulate concurrent workers and check every launch against its dependencies."""
        import h100_parallel as q
        from unittest.mock import patch
        import json
        with tempfile.TemporaryDirectory() as folder,redirect_stdout(io.StringIO()):
            args=master.parse(["full","--reports",folder,"--gpus","8","--energy"])
            jobs=master.plan(args)
            deps=q.graph(jobs,True)
            done=set()
            active={}
            started=set()
            devices=[str(i) for i in range(8)]
            def launch(cmd,env,stdout,stderr):
                slot=env["CUDA_VISIBLE_DEVICES"]
                job=(cmd[-3],cmd[-2],int(cmd[-1]))
                self.assertNotIn(slot,active)
                self.assertIn(slot,devices)
                self.assertNotIn(job,started)
                self.assertTrue(deps[job]<=done)
                self.assertNotIn(q.resource(job),{q.resource(j) for j in active.values()})
                started.add(job)
                active[slot]=job
                class Process:
                    ticks=len(started)%4+1
                    def poll(self):
                        self.ticks-=1
                        if self.ticks>0:
                            return None
                        done.add(job)
                        active.pop(slot)
                        return 0
                return Process()
            with patch.object(q.subprocess,"Popen",side_effect=launch),patch.object(q.time,"sleep"):
                self.assertEqual(q.dispatch(args,jobs,devices),[])
            self.assertEqual(done,set(deps))
            self.assertFalse(active)
            path,=(Path(folder)/"logs").glob("*.jsonl")
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual({r["slot"] for r in rows},set(devices))
            self.assertEqual(len(rows),2*len(deps))

    def test_subprocess_pinning_and_failed_fit(self):
        import sys,json
        from unittest.mock import patch
        import h100_parallel as q
        with tempfile.TemporaryDirectory() as folder,redirect_stdout(io.StringIO()):
            args=master.parse(["main","--datasets","objbg","--reports",folder,"--gpus","2"])
            jobs=master.plan(args)
            def cmd(a,job):
                code=int(job==("core","objbg",1))
                return [sys.executable,"-c",
                       "import os,sys; print(os.environ['CUDA_VISIBLE_DEVICES']); sys.exit("+str(code)+")"]
            with patch.object(q,"command",side_effect=cmd):
                self.assertEqual(q.dispatch(args,jobs,["5","7"]),["core-objbg-s1"])
            path,=(Path(folder)/"logs").glob("*.jsonl")
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            successful=[r for r in rows if r["status"]=="ok"]
            self.assertEqual({r["slot"] for r in successful},{"5","7"})
            skipped={r["name"] for r in rows if r["status"]=="dependency"}
            self.assertEqual(skipped,{"profile-objbg-all","review-objbg-s1",
                                       "stress-objbg-s1","mechanism-objbg-s1"})
            for r in successful:
                txt,=path.parent.glob("*-"+r["name"]+".log")
                self.assertEqual(txt.read_text().strip(),r["slot"])


if __name__=="__main__":
    unittest.main()
