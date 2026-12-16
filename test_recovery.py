"""Offline tests for the accuracy-first training and evaluation entry point."""
import contextlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import h5py
import numpy as np
import torch

import recover
import report_recovery
import recovery_data as rd
import recovery_train as rt
from backbone import build, forward, readout
from experiment import loss_fn, read, recipe
from models.spike_layer_adaptive import AdLIFAct
from recovery_cost import macs
from recovery_eval import fixed_fit, fold, select
from recovery_model import (CHOICES, PARTS, balance_spatial, fast_head, features, hard_steps,
                            load_bundle, predict)
from recovery_scan import RemoteArchive
from residual import apply, fit, sketch


def setUpModule():
    torch.set_num_threads(2)
    torch.manual_seed(81)


class TestInput(unittest.TestCase):
    def test_fps_reference_and_degenerate(self):
        rng = np.random.default_rng(404)
        xyz = rng.normal(size=(3, 59, 3)).astype("f")
        xyz[2] = 0
        got = rd.fps_indices(torch.from_numpy(xyz), 32, "cpu", chunk=2)
        for points, actual in zip(xyz, got):
            path = [0]
            for _ in range(31):
                d = ((points[:, None] - points[path])**2).sum(2).min(1)
                d[path] = -1
                path.append(int(d.argmax()))
            self.assertEqual(path, actual.tolist())

    def test_hdf5_no_normalization_and_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "scan.h5"
            rng = np.random.default_rng(9)
            x = (rng.normal(size=(4, 43, 3)) * 3 + 6).astype("f")
            with h5py.File(path, "w") as f:
                f["data"], f["label"], f["mask"] = x, np.arange(4)[:, None], np.ones((4, 43))
            first, y, _ = rd.from_h5(path, "first", root, "cpu", 24)
            np.testing.assert_array_equal(first.numpy(), x[:, :24])
            self.assertEqual(y.tolist(), [0, 1, 2, 3])
            old, _, _ = rd.from_h5(path, "legacy", root, "cpu", 24)
            torch.testing.assert_close(old.norm(dim=-1).amax(1), torch.ones(4))
            self.assertGreater(first.mean().item(), 5.)
            a, _, info = rd.from_h5(path, "fps", root, "cpu", 24)
            self.assertTrue(torch.equal(a[:, 0], first[:, 0]))
            with patch("recovery_data.fps_indices", side_effect=AssertionError("not cached")):
                b, _, meta = rd.from_h5(path, "fps", root, "cpu", 24)
            self.assertEqual(info, meta)
            self.assertTrue(torch.equal(a, b))
            idx = next(root.glob("fps*.npy"))
            np.save(idx, np.zeros((4, 24), dtype=np.int32))
            with self.assertRaises(ValueError):
                rd.from_h5(path, "fps", root, "cpu", 24)
            self.assertTrue(torch.equal(rd.fixed_order(a), rd.fixed_order(a)))
            self.assertTrue(torch.equal(a.sort(1).values, rd.fixed_order(a).sort(1).values))

    def test_no_silent_raw_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            np.savez(root / "objbg.npz", x=np.zeros((2, 1024, 3)))
            with self.assertRaisesRegex(FileNotFoundError, "normalized NPZ"):
                rd.prepare_data(root, "objbg", "cpu")
            bogus = root / "raw" / "h5_files" / "main_split_nobg" / "test_objectdataset.h5"
            bogus.parent.mkdir(parents=True)
            bogus.write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                rd.scan_sources(root, "objonly")
            with zipfile.ZipFile(root / "wrong.zip", "w") as z:
                z.writestr("h5_files/main_split/training_objectdataset.h5", b"wrong")
            with self.assertRaises(ValueError):
                rd.scan_sources(root, "objbg", archive=root / "wrong.zip")

    def test_range_rejects_full_download(self):
        stream = RemoteArchive()
        response = io.BytesIO()
        response.status = 200
        with patch("urllib.request.urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "range"):
                stream.read(32)


class TestModel(unittest.TestCase):
    def test_native_training_gradient_and_default_recipe(self):
        args = recover.arguments([])
        c = recipe(args.training, args)
        self.assertEqual((c["mode"], c["k"], c["steps"], c["points"], c["batch"], args.epochs),
                         ("native", 20, 4, 1024, 32, 300))
        a, b = build(3), build(3)
        b.load_state_dict(a.state_dict())
        x, y = torch.randn(4, 40, 3), torch.tensor([0, 1, 2, 1])
        torch.manual_seed(17)
        loss, z = loss_fn(a, x, y, c)
        loss.backward()
        torch.manual_seed(17)
        ref = b(x)
        expected = b.model.get_loss(ref, y, label_smoothing=.2)
        expected.backward()
        torch.testing.assert_close(z, ref["x"], rtol=0, atol=0)
        torch.testing.assert_close(loss, expected, rtol=0, atol=0)
        n = 0
        for p, q in zip(a.parameters(), b.parameters()):
            if q.grad is not None:
                torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
                n += 1
        self.assertGreater(n, 15)

    def test_hard_steps_outer_branches_and_resets(self):
        for steps in (1, 2, 4, 6):
            act = AdLIFAct(steps)
            act.set_spike_state(True)
            x = torch.randn(steps, 8, 720) * 2
            x[:, 0, :5] = torch.tensor([-1., 0., .5, 1., 2.])
            self.assertTrue(torch.equal(hard_steps(x), act(x)))

    @torch.inference_mode()
    def test_head_and_descriptors(self):
        net = build(5).eval()
        for layer in (net.model.conv2, net.model.conv3):
            layer[1].bn3.weight[::3].neg_()
        net.model.conv5[1].bn2.bias.uniform_(-1, 1)
        x = torch.randn(6, 45, 3)
        h = forward(net, x, return_graph=True)
        z, pool = fast_head(net, h)
        torch.testing.assert_close(z, readout(net, [h]), atol=0, rtol=0)
        torch.testing.assert_close(z, predict(net, x, "fast"))
        f = features(x, h, pool, PARTS)
        for name in ("rate", "xyz", "additive", "joint"):
            torch.testing.assert_close(f[name], sketch(x, [h], name))
        cov = f["spatial_pool"][:, 2048:].view(len(x), 27, -1)
        torch.testing.assert_close(cov.sum(1), torch.zeros_like(cov[:, 0]), atol=2e-6, rtol=0)
        with patch("recovery_model.features", side_effect=AssertionError("unused sketch")):
            self.assertTrue(torch.equal(z, predict(net, x, "joint", {"gain": 0.})))

    def test_ridge_primal_dual_and_export(self):
        for d in (5, 90, 2080):
            x, z, y = torch.randn(42, d), torch.randn(42, 4), torch.arange(42) % 4
            x[:, :4] = torch.nn.functional.one_hot(y, 4).float() * 40
            a, scale = balance_spatial(x, 30) if d == 2080 else (x, None)
            p, _ = fit(a, z, y, torch.arange(30), torch.arange(30, 42))
            self.assertGreater(p["gain"], 0.)
            q = fixed_fit(a[:30], z[:30], y[:30], p["gain"], p["lam"])
            expected = apply(z, a, p)
            q = fold("spatial_pool" if d == 2080 else "rate", q, scale)
            torch.testing.assert_close(apply(z, x, q), expected, rtol=1e-5, atol=2e-5)

    def test_selection_and_accounting(self):
        scores = {name: {"correct": 1} for name in CHOICES}
        self.assertEqual(select(scores), "fast")
        scores["native"]["correct"] = 2
        self.assertEqual(select(scores), "native")
        scores["spatial_pool"]["correct"] = 3
        self.assertEqual(select(scores), "spatial_pool")
        baseline = macs("native", 15, {})
        fast = macs("fast", 15, {})
        self.assertEqual(baseline["graph_projections"], 20 * fast["graph_projections"])
        self.assertEqual(fast, macs("joint", 15, {"joint": {"gain": 0.}}))
        w = torch.empty(13824, 15)
        active = macs("joint", 15, {"joint": {"gain": 1., "weight": w}})
        self.assertEqual(active["total"] - fast["total"], 1024 * 13824 + w.numel())
        self.assertLess(active["total"], baseline["total"])
        self.assertEqual(macs("joint_fixed", 15, {"joint_fixed": {"gain": .5, "weight": w}}), active)

    @torch.inference_mode()
    def test_fixed_controls_reuse_features(self):
        net = build(3).eval()
        x = torch.randn(3, 40, 3)
        for name, width in (("joint", 13824), ("rate", 512)):
            p = {"gain": .5, "lam": .3, "weight": torch.randn(width, 3), "bias": torch.randn(3)}
            torch.testing.assert_close(predict(net, x, name + "_fixed", p), predict(net, x, name, p))


class TestExperiment(unittest.TestCase):
    def setUp(self):
        self.a = recover.arguments(["--device", "cpu", "--batch", "4", "--eval-batch", "3",
                                    "--epochs", "2", "--trials", "1", "--warmup", "0"])
        self.a.points, self.a.classes = 32, 3
        self.x = torch.randn(24, 32, 3, generator=torch.Generator().manual_seed(2))
        self.y = torch.arange(24) % 3
        self.data = (self.x, self.y, torch.arange(12), torch.arange(12, 18), torch.arange(18, 24))
        self.info = {"points": 32, "classes": 3, "dataset": "objbg"}
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "objbg-native-fps-shuffled-s0"
        self.root.mkdir()

    def test_full_fit_resume(self):
        c = recipe("native", self.a)
        args = (c, {}, self.x, self.y, torch.arange(18), self.a, 2)
        direct, resumed = self.root / "one", self.root / "two"
        save = rt.save

        def interrupt(path, obj):
            save(path, obj)
            if path.name == "last.pt":
                raise InterruptedError()

        with contextlib.redirect_stdout(io.StringIO()):
            rt.full_fit(direct, *args)
            with patch("recovery_train.save", side_effect=interrupt):
                with self.assertRaises(InterruptedError):
                    rt.full_fit(resumed, *args)
            rt.full_fit(resumed, *args)
        a, b = read(direct / "last.pt"), read(resumed / "last.pt")
        for k, w in a["model"].items():
            torch.testing.assert_close(w, b["model"][k], atol=0, rtol=0)
        self.assertEqual(a["history"][0]["lr"], .1)
        self.assertAlmostEqual(a["history"][1]["lr"], .0505)
        self.assertEqual(a["scheduler"], b["scheduler"])

    def test_end_to_end_lock_artifact_and_idempotence(self):
        def run():
            with contextlib.redirect_stdout(io.StringIO()), recover.exclusive(self.root / ".running"):
                recover.run(self.root, self.data, self.info, self.a, {"device": "cpu"})
        self.a.validation_only = True
        with patch("recover.test_once", side_effect=AssertionError("test used early")):
            run()
        lock_path = self.root / "selection" / "locked.json"
        lock = lock_path.read_bytes()
        self.assertFalse((self.root / "full" / "scores.npz").exists())
        self.a.validation_only = False
        for protocol in ("full", "holdout"):
            self.a.protocol = protocol
            run()
            self.assertEqual(lock, lock_path.read_bytes())
            dst = self.root / protocol
            with contextlib.redirect_stdout(io.StringIO()):
                found = report_recovery.collect(self.root.parent, protocol)
            self.assertEqual(len(found), 1)
            report = json.loads((dst / "report.json").read_text())
            self.assertNotIn(report["choice"], ("joint_fixed", "rate_fixed"))
            self.assertEqual(report["settings"]["joint_fixed"], report["settings"]["rate_fixed"])
            self.assertEqual(report["settings"]["joint_fixed"]["gain"], .5)
            self.assertTrue(report["test"][report["choice"]]["legacy_mean_of_batch32_pct"] >= 0.)
            classify, _, name = load_bundle(dst / "bundle.pt")
            self.assertEqual(name, json.loads(lock)["choice"])
            with np.load(dst / "scores.npz") as scores:
                test_ids = self.data[-1]
                np.testing.assert_array_equal(scores["ids"], test_ids.numpy())
                z = torch.cat([classify(self.x[i]) for i in test_ids.split(3)])
                torch.testing.assert_close(z, torch.from_numpy(scores[name]))
            with tarfile.open(dst / "details.tgz") as f:
                self.assertFalse(any(n.endswith((".pt", ".h5")) for n in f.getnames()))
            with patch("recover.test_once", side_effect=AssertionError("retested")):
                run()
        self.a.epochs += 1
        with self.assertRaisesRegex(ValueError, "settings changed"):
            run()


if __name__ == "__main__":
    unittest.main(verbosity=2)
