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


if __name__=="__main__":
    unittest.main()
