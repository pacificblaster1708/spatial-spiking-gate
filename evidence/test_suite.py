"""Synthetic correctness checks only. No benchmark numbers are produced by these tests."""
import argparse
from contextlib import redirect_stdout
import io
import itertools
import zipfile
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from torch.nn import functional as F

import recover
from backbone import build, forward, cutoff, repeated
from experiment import recipe
from recovery_eval import fixed_fit
from recovery_model import features
from residual import apply, balanced_logits
from . import alignment as A, controls, dense, routing, calibration
from . import __main__ as launch
from .shifts import CELLS, corrupt, SCHEDULE
from .stats import paired_rows, metrics, load_json


def setUpModule():
    torch.set_num_threads(2)
    torch.manual_seed(9)


class Algebra(unittest.TestCase):
    def test_enumeration(self):
        torch.manual_seed(32)
        for n in (2,3,5,6):
            pos=torch.randn(1,n,3,dtype=torch.double)
            phi=A.lattice(A.normalize(pos))
            h=torch.randint(2,(1,n,5)).double()
            q=torch.cat([A.joint(phi,h[:,perm,:]) for perm in itertools.permutations(range(n))])
            prod=phi.mean(1).unsqueeze(2)*h.mean(1).unsqueeze(1)
            torch.testing.assert_close(q.mean(0),prod[0],atol=1.e-12,rtol=0)
            centered=q-prod
            G,R=A.moments(phi,h)
            B=A.accumulate(G,R)
            moment=torch.einsum("sac,sbc->cab",centered,centered)/len(q)
            torch.testing.assert_close(moment,B,atol=1.e-12,rtol=0)
            # A single common permutation retains off-diagonal channel covariance.
            W=torch.randn(27,5,dtype=torch.double)
            H=h-h.mean(1,keepdim=True)
            exact=torch.trace(G[0]@W@(H[0].T@H[0]/n)@W.T)/(n-1)
            observed=(centered*W).sum((1,2)).square().mean()
            torch.testing.assert_close(exact,observed,atol=1.e-12,rtol=0)
            torch.testing.assert_close(centered.square().sum((1,2)).mean(),
                G[0].trace()*R.sum(),atol=1.e-12,rtol=0)

    def test_dense_ridge_vs_factorization(self):
        for n in (7,30):
            torch.manual_seed(n)
            d,c,k=4,3,4
            x=torch.randn(n,d*c)
            z=torch.randn(n,k)
            y=torch.arange(n)%k
            C=torch.randn(c,d,d).double()
            P=A.penalty(C@C.transpose(1,2))
            gamma,lam=1.3,.3
            actual=A.penalized_fit(x,z,y,P,gamma,lam)
            centered=x-x.mean(0)
            X=(centered/centered.square().sum(1).mean().sqrt()).double()
            target=F.one_hot(y,k).float()
            rhs=target-target.mean(0)
            H=torch.eye(c*d,dtype=torch.double)
            for i in range(c):
                H[i::c,i::c]+=gamma*P[i]
            coef=torch.linalg.solve(X.T@X+lam*H,X.T@rhs.double())
            ref=X@coef
            ref=ref*balanced_logits(z).square().mean().sqrt()/balanced_logits(ref).square().mean().sqrt()
            got=x@actual["weight"]+actual["bias"]
            torch.testing.assert_close(got,ref.float(),atol=3e-6,rtol=1e-5)
            base=A.penalized_fit(x,z,y,P,0.,lam)
            torch.testing.assert_close(base["weight"],fixed_fit(x,z,y,1.,lam)["weight"])
        zero=A.penalty(torch.zeros_like(P))
        self.assertTrue(torch.isfinite(zero).all())
        self.assertFalse(zero.any())

    def test_features_and_counterfactual(self):
        net=build(3).eval()
        pos=torch.randn(3,48,3)
        with torch.no_grad():
            h,u=A.graph(net,pos,True)
            torch.testing.assert_close(h,forward(net,pos,return_graph=True),atol=0,rtol=0)
            d,P=A.describe(pos,h,[1,2,3],u)
            self.assertTrue(torch.isfinite(P).all())
            torch.testing.assert_close(d["joint"],features(pos,h,None,["joint"])["joint"])
            torch.testing.assert_close(d["independent"]+d["covariance"],d["joint"])
            for width in (2,3,4):
                phi=A.lattice(A.normalize(pos),width)
                torch.testing.assert_close(phi.sum(2),torch.ones(3,48),atol=1e-6,rtol=1.e-6)
            for seed in A.SHUFFLES:
                changed=A.shuffled(h,[1,2,3],seed)
                torch.testing.assert_close(changed.sum(1),h.sum(1))
                torch.testing.assert_close(changed[1:],A.shuffled(h[1:],[2,3],seed))
            for name,v in A.variants(d,True):
                self.assertEqual(v.size(0),3)
                self.assertTrue(torch.isfinite(v).all(),name)

    def test_routing_bound(self):
        z=torch.randn(500,15,dtype=torch.double)
        d=torch.randn_like(z)*.1
        beta,perp=routing.decompose(z,z+d)
        zc=z-z.mean(1,keepdim=True)
        torch.testing.assert_close(d-d.mean(1,keepdim=True),perp+beta*zc)
        torch.testing.assert_close((perp*zc).sum(1),torch.zeros(len(z),dtype=z.dtype))
        mask=routing.margins(z)>d.max(1).values-d.min(1).values
        self.assertTrue(mask.any())
        self.assertTrue((z[mask].argmax(1)==(z+d)[mask].argmax(1)).all())
        net=build(3).eval()
        pos=torch.randn(4,40,3)
        p=dict(weight=torch.randn(27*512,3),bias=torch.randn(3),gain=.5)
        z=routing.predict(net,pos,dict(gain=0),0)
        self.assertTrue(torch.equal(z,routing.predict(net,pos,p,-1)))
        torch.testing.assert_close(routing.predict(net,pos,p,None),routing.predict(net,pos,p,1.e9))

    def test_static_threshold(self):
        x=torch.linspace(-3.,3.,20001,dtype=torch.double)
        for t in (1,2,4,6,8):
            for alpha,leak in ((0.,1.),(.5,.8),(.5,1.)):
                ref=repeated(x,t,alpha,leak)
                self.assertTrue(torch.equal(ref.bool(),x>cutoff(t,alpha,leak)))


class Pipeline(unittest.TestCase):
    def test_shifts_and_statistics(self):
        x=np.random.default_rng(57).normal(size=(6,40,3)).astype("f")
        for key,s in CELLS:
            a=corrupt(x,range(6),key,s)
            self.assertTrue(np.isfinite(a).all())
            self.assertEqual(a.shape,x.shape)
            self.assertTrue(np.array_equal(a[3:],corrupt(x[3:],range(3,6),key,s)))
            if key=="rotation":
                np.testing.assert_allclose(np.linalg.norm(a[:,0]-a[:,1],axis=1),
                                           np.linalg.norm(x[:,0]-x[:,1],axis=1),atol=2.e-6)
        y=np.arange(6)%3
        pair=paired_rows([y,y],[y,y],y)
        self.assertEqual(pair["hi"],0.)
        self.assertIsNone(pair["mcnemar_p"])
        self.assertEqual(metrics(np.eye(3)[y],y)["oa"],100.)

    def test_arms(self):
        a=launch.options(launch.parser(["first","--device","cpu","--epochs","1"]),"objbg",0)
        a.classes,a.batch,a.points=3,3,48
        for name in dict.fromkeys(k for group in controls.FAMILIES.values() for k in group):
            with self.subTest(arm=name):
                net,c=controls.components(name,a)
                x=torch.randn(3,48,3)
                loss=controls.arm_loss(net.train(),x,torch.arange(3),c)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None))
                with torch.no_grad():
                    self.assertEqual(controls.arm_forward(net.eval(),x,c).shape,(3,3))

    def test_dense(self):
        for task in ("part","s3dis"):
            x,y,c,_,_=dense.synthetic(task)
            for arm in dense.DENSE_ARMS:
                with self.subTest(task=task,arm=arm):
                    net=dense.SpatialSegmentation(task,arm)
                    z=net(x[:2],c[:2])
                    loss=F.cross_entropy(z,y[:2].long())
                    loss.backward()
                    self.assertTrue(torch.isfinite(loss))
                    self.assertTrue(torch.isfinite(net.proj.weight.grad).all())
                    self.assertEqual(z.shape,(2,50 if task=="part" else 13,x.size(1)))

    def test_rank_replay_exact(self):
        # Exhaust all calibration samples and all held-out units, with ties
        # shared between different models. No i.i.d. assumption for this test.
        g=np.array([[0,1,1,3,5,9],[2,0,1,4,4,7]],dtype=float)
        z=np.stack((g,np.zeros_like(g)),axis=-1)
        post=z.copy()
        post[0,[0,2,3],1]=20.
        post[1,[0,2,4],1]=20.
        scores=calibration.disagreements(z,post)
        np.testing.assert_array_equal(scores,[2,0,1,3,4,0])
        for n in (1,2,3,4,5):
            prob=calibration.skip_probabilities(g,scores,n)
            exact=np.zeros_like(prob)
            for row in range(g.shape[1]):
                subsets=list(itertools.combinations(sorted(set(range(g.shape[1]))-{row}),n))
                tau=[calibration.threshold(z[:,ids],post[:,ids]) for ids in subsets]
                exact[:,row]=(g[:,row,None]>np.array(tau)).mean(1)
            np.testing.assert_allclose(prob,exact,atol=1e-14)
        self.assertTrue(np.isinf(calibration.threshold(z,post,.001)))
        self.assertEqual(calibration.threshold(z,post,.3),3.)
        items=list(calibration.exact(z,post,np.arange(6)%2,[True,True]))
        self.assertEqual(len(items),1)
        from .archive import score_controls
        controls=list(score_controls(z,post,np.arange(6)%2,[True,True]))
        self.assertEqual(len(controls),5)
        for k in ("used","disagreements","net"):
            self.assertAlmostEqual(items[0][k],controls[0][k])
        self.assertLessEqual(items[0]["any_model_pct"],items[0]["bound_pct"])
        self.assertEqual(len(list(calibration.replay(z,post,np.arange(6)%2,[True,True],2))),5)
        self.assertTrue(np.isfinite(calibration.temperature_audit(z[0],np.arange(6)%2)["nll"]))

    def test_dense_resume(self):
        with tempfile.TemporaryDirectory() as folder,redirect_stdout(io.StringIO()):
            for task in ("part","s3dis"):
                cfg=argparse.Namespace(task=task,arm="spatial",epochs=1,batch=3,device="cpu",
                         hashes={"source":"test"},smoke=True,out=Path(folder))
                data=dense.synthetic(task)
                dense.fit(cfg,data,0)
                directory=cfg.out/task/"seed_0"/cfg.arm
                initial=load_json(directory/"report.json")
                self.assertEqual(initial["purpose"],"synthetic")
                dense.fit(cfg,data,0)
                self.assertEqual(initial,load_json(directory/"report.json"))
                (directory/"report.json").unlink()
                dense.fit(cfg,data,0)
                self.assertEqual(initial,load_json(directory/"report.json"))
                cfg.batch=2
                with self.assertRaises(ValueError):
                    dense.fit(cfg,data,0)

    def test_tex_gate(self):
        from .report import write_tex
        with tempfile.TemporaryDirectory() as folder:
            dest=Path(folder)
            rows=[dict(dataset="pb",protocol="full",stage=stage,method=key,device="cuda",epochs=300,
                       seeds="0 1 2",oa=10.4,oa_sd=.45) for stage,key in [
                       ("clean","native"),("clean","fast"),("clean","locked"),
                       ("pair","ordinary"),("pair","regularized")]]
            out=dest/"native-results.tex"
            write_tex(dest,rows,[])
            self.assertIn("PB-T50-RS",out.read_text())
            for field,value in (("seeds","0 1"),("device","cpu"),("epochs",1)):
                write_tex(dest,rows[:-1]+[dict(rows[-1],**{field:value})],[])
                self.assertNotIn("PB-T50-RS",out.read_text())

    def test_hierarchy_and_instrumentation(self):
        import review_probes as probes
        from review_training import reducing_gate
        x=torch.tensor([[.1,.8,.99,.4],[.2,-.2,.1,.13]],requires_grad=True)
        grad=[]
        for route in ("max","first","uniform","argmax"):
            y=reducing_gate(x,route,True)
            self.assertTrue(torch.equal(y,reducing_gate(x,"max",False)))
            grad.append(torch.autograd.grad(y.sum(),x)[0])
        torch.testing.assert_close(grad[0],grad[-1])
        self.assertFalse(torch.equal(grad[0],grad[1]))
        net=build(3).eval()
        with torch.inference_mode():
            pos=torch.randn(4,32,3)
            p=dict(gain=.5,weight=torch.randn(27*512,3),bias=torch.randn(3))
            seen=[]
            out=probes.instrumented(net,pos,p,lambda j,n:seen.append((j,n)))
            self.assertEqual(len(seen),22)
            torch.testing.assert_close(out,routing.predict(net,pos,p,None))
            self.assertEqual(len(probes.cells()),19)
            self.assertEqual(list(probes.order_indices([42],32,3)[0]),
                             list(probes.order_indices([1,42],32,3)[1]))

    def test_manifest_and_plan(self):
        self.assertEqual(launch.plan(launch.parser(["first"])),[("first","objbg",0)])
        self.assertEqual(len(launch.plan(launch.parser(["core"]))),15)
        self.assertEqual(len(launch.plan(launch.parser(["dense"]))),6)
        with tempfile.TemporaryDirectory() as tmp:
            launch.init(Path(tmp),dict(x=1))
            with self.assertRaises(ValueError):
                launch.init(Path(tmp),dict(x=2))

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            p=Path(folder)
            for protocol in ("full","holdout"):
                opts=launch.parser(["first","--device","cpu","--out",str(p/"trainer"),
                      "--evidence",str(p/"evidence"),"--reports",str(p/"reports"),"--protocol",protocol,
                      "--epochs","1","--batch","4","--eval-batch","3","--trials","1","--warmup","0"])
                a=launch.options(opts,"objbg",0)
                a.classes,a.points=3,32
                info=dict(classes=3,dataset="objbg",points=32,sampling="fps",xyz_sha256="test")
                runtime={"device":"cpu"}
                g=torch.Generator().manual_seed(31)
                data=(torch.randn(24,32,3,generator=g),torch.arange(24)%3,
                      torch.arange(12),torch.arange(12,18),torch.arange(18,24))
                root=launch.directory(a,info)
                root.mkdir(parents=True,exist_ok=True)
                recover.run(root,data,info,a,runtime)
                launch.verify_existing(root,data,info,a)
                launch.study_one(root,data,info,a,opts,runtime,"first")
                launch.study_one(root,data,info,a,opts,runtime,"first")
                launch.study_one(root,data,info,a,opts,runtime,"mechanism")
                if protocol=="full":
                    launch.study_one(root,data,info,a,opts,runtime,"stress")
                    from unittest.mock import patch
                    import profile_routing
                    with patch.object(launch,"options",return_value=a):
                        profile_routing.run(opts,"objbg",[0],data,info,runtime)
                        profile_routing.run(opts,"objbg",[0],data,info,runtime)
                        import review_probes as probes
                        import review_training as more
                        record=profile_routing.inputs(opts,"objbg",[0],data,info)[0]
                        probes.run(record,data,root,runtime)
                        probes.run(record,data,root,runtime)
                        more.run(record,data)
                        more.run(record,data)
                        import h100_parallel
                        with patch.object(launch,"prepare_data",return_value=(data,info)):
                            # Resume an extended arm written by serial mode and
                            # write a new standard arm as a per-GPU worker.
                            for stage in ("arm.group_max","arm.t1","arm.t1"):
                                h100_parallel.execute(opts,runtime,stage,"objbg",0)
                        rev=record["directory"]/"review"
                        self.assertEqual(load_json(rev/"counterfactual.json")["factual_mismatches"],0)
                        self.assertEqual(len(list(rev.glob("order_*.npz"))),10)
                        self.assertEqual(load_json(rev/"ten_views.json")["draw"],10)
                    opts.groups=["transfer"]
                    launch.study_one(root,data,info,a,opts,runtime,"controls")
                e=opts.evidence/protocol/"objbg"/"s0"
                self.assertTrue((e/"pair"/"route.json").is_file())
                self.assertTrue((e/"mechanism"/"scores.npz").is_file())
                self.assertEqual(load_json(e/"pair"/"lock.json")["validation_n"],6)
                if protocol=="full":
                    self.assertEqual(len(list((e/"stress").glob("*.npz"))),34)
            import h100_suite as master
            from review_audit import Inspector
            from review_tables import derive
            cfg=master.parse(["audit","--datasets","objbg"])
            cfg.out,cfg.reports,cfg.evidence=opts.out,opts.reports,opts.evidence
            inspector=Inspector(cfg)
            inspector.epochs,inspector.device,inspector.train_batch=1,"cpu",4
            inspector.trials,inspector.warmup,inspector.eval_batch=1,0,3
            inspector.classes={"objbg":3}
            inspector.counts={"objbg":(18,6)}
            count=0
            for key,s,stage,arm,rel,names in master.expected(cfg):
                if s!=0 or stage not in ("core","stress","controls","mechanism","review"):
                    continue
                path=cfg.evidence/rel
                if all((path/name).exists() for name in names) and arm!="stages":
                    inspector.verify(key,s,stage,arm,path,names)
                    count+=1
            self.assertGreater(count,45)
            from unittest.mock import patch
            with patch.object(master,"REPEATS",tuple(f"order_32_{n}" for n in range(10))):
                with patch("review_audit.Inspector",return_value=inspector):
                    checked=master.status(cfg,deep=True)
            self.assertEqual(sum(r["state"]=="invalid" for r in checked),1)  # No CUDA events on this host.
            self.assertEqual([r["arm"] for r in checked if r["state"]=="invalid"],["stages"])
            self.assertTrue(any(r["state"]=="missing" for r in checked))
            additions=derive(cfg,checked)
            self.assertIn("tables/repeat_tests.csv",additions)
            self.assertIn("tables/interventions.csv",additions)
            from .report import export
            export(opts,pack=True,extras=additions)
            from review_audit import deliver
            (opts.evidence/"unrelated.json").write_text("{}")
            with patch.object(master,"REPEATS",tuple(f"order_32_{n}" for n in range(10))):
                deliver(cfg,[r for r in checked if r["arm"]!="stages"])
            self.assertFalse(load_json(cfg.reports/"coverage.json")["complete_seven_settings"])
            self.assertTrue((opts.reports/"clean.csv").is_file())
            self.assertTrue((opts.reports/"replay_exact.csv").is_file())
            self.assertTrue((opts.reports/"replay_controls.csv").is_file())
            self.assertTrue((opts.reports/"profile_timing.csv").is_file())
            pr=load_json(opts.evidence/"full"/"objbg"/"s0"/"profiles"/"seeds-0"/"profile.json")
            self.assertTrue(pr["verified"])
            self.assertEqual(len(pr["rows"]),4)
            with zipfile.ZipFile(opts.reports/"ssg-evidence.zip") as arch:
                self.assertIn("checks/audit.csv",arch.namelist())
                self.assertIn("tables/repeat_tests.csv",arch.namelist())
                self.assertFalse(any(n.endswith("unrelated.json") for n in arch.namelist()))
                self.assertTrue(any(n.endswith("clean.npz") for n in arch.namelist()))
                self.assertFalse(any(n.endswith(".pt") for n in arch.namelist()))


if __name__=="__main__":
    unittest.main()
