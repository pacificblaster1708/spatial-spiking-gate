# Where Spikes Occur
## Pilot replication and older low-level commands

**Pilot result.** A frozen 128-point spiking graph network evaluated on eight disjoint groups from each ModelNet10 object reached 798/908 (87.89%) without the correction and 833/908 (91.74%) with resolution-matched calibration. This is exploratory. Nightstands account for 28 of 35 net gains. The best observed recipe is results/pilot/best.pt plus results/refit/joint.pt, with --blocks 8. The first calibration in results/eval/joint.pt reached 822/908 in this setting. Using a single dense graph at the wrong density severely degrades the result.

    python predict.py points.npy --blocks 8 --correction results/refit/joint.pt

The pilot uses the four-block graph backbone and temporal classifier trained from scratch at reduced point count. No CUDA training, ModelNet40 experiment or energy measurement was performed for this release.

Run commands from the project root. See README.md for the full-resolution launcher. The following commands target the CPU pilot and legacy entry points. Data are excluded.

### Inspect the actual results offline

Python 3.12 and NumPy suffice for the saved-score audit.

    python audit.py

This checks correct/incorrect pairs, validation selection, partition scores, test indices, timing summaries and the hashes of the saved evidence. To check the neural implementation, use PyTorch 2.8.0 and NumPy 2.3.5, or a compatible installation.

    python -m pip install -r requirements.txt
    python checks.py

For a CUDA system install the corresponding GPU build of PyTorch. The pilot ran on Windows with a Core i7-1355U, Python 3.12 and torch 2.8.0+cpu. No PyTorch Geometric extension is required. Timing depends on the host and thread settings. The original dense code can require substantial accelerator memory.

### Run inference with the included pilot

    import numpy as np
    import torch
    from backbone import build, forward
    from residual import Predictor
    model = build(classes=10, k=20, steps=4, weights="results/pilot/best.pt").eval()
    params = torch.load("results/eval/joint.pt", map_location="cpu", weights_only=True)
    enhanced = Predictor(model, params).eval()
    # Use a batch with shape [B,128,3] in the same coordinate system as training.
    points = torch.from_numpy(np.load("clouds.npz")["x"][:4,:128]).float()
    with torch.inference_mode():
        original = forward(model, points, "native")
        fast = forward(model, points, "factor")
        corrected = enhanced(points)
        whole_boundary = forward(model, points, "union")

The classifier output is a logit tensor. The released class order is alphabetical. ModelNet10 labels are bathtub, bed, chair, desk, dresser, monitor, night_stand, sofa, table and toilet. For the other checkpoints use the class order in their shape names file. The correction is checkpoint-specific. Never attach the included correction to another model. The factor path preserves the analytical decisions. A real floating-point backend can still change near-boundary values. Use the paired reports to detect this.

For a normalized array of 1,024 unordered XYZ rows per object, pass a NumPy .npy file. Rows should already be randomly ordered, as in the mesh sampler. Do not use a single 1,024-point graph with the default small-graph weights. The distribution shift is substantial.

    python predict.py points.npy --blocks 8
    python predict.py points.npy --blocks 8 --correction none
    python predict.py points.npy --blocks 8 --correction results/refit/joint.pt

The first command runs the main spatial correction. The second runs the paired uncorrected classifier. The third runs the later exploratory calibration. Use one block on 128-point inputs.

### Reproduce the pilot

Download the ModelNet10 archive subject to the Princeton ModelNet terms from https://3dvision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip . SHA-256 of the original archive is 9d8679435fc07d1d26f13009878db164a7aa8ea5e7ea3c8880e42794b7307d51. No archive extraction is required. Use fresh destination folders to preserve the evidence. The training step is optional for reproducing evaluation using the included checkpoint.

    python mesh.py ModelNet10.zip
    python train.py --data clouds.npz --out runs/pilot --points 128 --epochs 12 --batch 32 --threads 5 --kind matched --optimizer adamw --lr 0.0015 --drop 0.3 --seed 7 --device cpu
    python evaluate.py --data clouds.npz --weights results/pilot/best.pt --points 128 --out runs/eval --reference --threads 4 --device cpu
    python diagnostics.py --data clouds.npz --weights results/pilot/best.pt --points 128 --out runs/probe128.json --joint runs/eval/joint.pt --threads 4 --device cpu
    python diagnostics.py --data clouds.npz --weights results/pilot/best.pt --points 1024 --out runs/probe1024.json --joint runs/eval/joint.pt --samples 16 --trials 12 --threads 4 --device cpu
    python partitions_eval.py --data clouds.npz --weights results/pilot/best.pt --joint runs/eval/joint.pt --out runs/blocks --threads 4 --device cpu
    python partitions_eval.py --data clouds.npz --weights results/pilot/best.pt --joint runs/eval/joint.pt --out runs/direct --block 1024 --blocks 1 --threads 4 --device cpu

Two exploratory diagnostics followed the initial evaluation. Both were motivated by observing earlier test results. No test labels enter their fitting process. Refit computes one training feature vector per object by averaging across eight disjoint blocks before fitting the same ridge head. Refresh resets BN running statistics, disables dropout, and processes 32 batches of eight randomly selected training objects using a single 1,024-point graph. It changes no learned weights. In this diagnostic only, the original correction is kept fixed to measure transfer after updating BN.

    python refit.py --data clouds.npz --weights results/pilot/best.pt --out runs/refit --threads 4 --device cpu
    python refresh.py --data clouds.npz --weights results/pilot/best.pt --out runs/refresh --threads 4 --device cpu
    python partitions_eval.py --data clouds.npz --weights runs/refresh/refreshed.pt --joint runs/eval/joint.pt --out runs/refresh --block 1024 --blocks 1 --threads 4 --device cpu
    python best_latency.py --data clouds.npz --weights results/pilot/best.pt --correction runs/refit/joint.pt --out runs/group_latency.json

Replace results/pilot/best.pt with runs/pilot/best.pt to evaluate a new training run. mesh.py generates one cloud per CAD model and preserves the train/test split. The first block is the 128-point pilot input. Block inference uses contiguous nonoverlapping partitions of the randomly sampled array. These are repeated calls to a shared 128-point model. Direct inference tests the very same learned weights on a single larger graph without retraining. Do not treat either as training at 1,024 points. The release records all inputs to the selection process in eval/report.json. The evaluation script has a --quick pipeline smoke test that is unsuitable for reporting.

### Full-size study with the author's data and weights

Set DATA to the directory with modelnet40_train.txt, modelnet40_test.txt, modelnet40_shape_names.txt and the category folders, using the original modelnet40_normal_resampled format. Use the corresponding modelnet10_* lists for ten classes. The data loader reads the first 1,024 XYZ rows and normalizes them. The new evaluator uses a fixed test order. The old loader shuffles test points, which can alter top-k ties.

    python train.py --data DATA --classes 40 --points 1024 --mode native --out runs/native40 --device cuda
    python evaluate.py --data DATA --classes 40 --points 1024 --weights runs/native40/best.pt --out runs/eval40 --reference --device cuda
    python diagnostics.py --data DATA --classes 40 --weights runs/native40/best.pt --out runs/probe40.json --joint runs/eval40/joint.pt --device cuda

A trained original best_model.pth with a matching state dict can replace runs/native40/best.pt. The evaluation loader is strict. Do not disable strictness to hide a class or architecture mismatch. Legacy weights may have been selected on the test set or trained on the new validation split. Such a run is for paired execution checks only. Retrain with a clean validation split for accuracy claims. Use only weights from a trusted source.

    python study.py --data DATA --out runs/full --classes 40 --plan main --dry-run
    python study.py --data DATA --out runs/full --classes 40 --plan main
    python study.py --data DATA --out runs/full --classes 40 --plan routing
    python study.py --data DATA --out runs/full --classes 40 --plan time
    python study.py --data DATA --out runs/full --classes 40 --plan sensitivity

The main grid is expensive. Each plan uses independent seeds 0, 1, 2 by default. Start with --dry-run to see commands. The native arm uses the original recurrence, width, k and readout. The training controls compare factorized recurrence, matched static surrogate, consistency under two point permutations and geometry-based tie resolution. The consistency option includes independent dropout draws and therefore also regularizes dropout. It doubles examples per batch. Routing, time and sensitivity screens use validation only. Study summaries contain mean and sample SD. These full-scale plans have not been run.

### Files and assumptions

Optional device-level experiment, untested here. On an otherwise idle CUDA GPU with a supported NVIDIA cumulative energy counter, install nvidia-ml-py and use the following command. The script resolves the physical device by UUID and intentionally fails if telemetry is unavailable. Use the matched checkpoint and correction appropriate to the supplied data.

    python gpu_meter.py --data DATA --weights runs/native40/best.pt --joint runs/eval40/joint.pt --out runs/gpu.json

The counter includes other activity on the board, including idle power. Inputs are staged on device. It excludes CPU and sensor energy. Use sufficiently long passes, document clock and power settings, confirm the UUID mapping for your platform, isolate other workloads and report raw repetitions. The script does not measure neuromorphic hardware or an RT network with separately evolving graphs. No energy results were inferred from CPU latency.

- models/ contains the supplied model implementation. Only the unused PyG import and hard-coded indexing device in dgcnn_cls.py were changed for portability. Its spiking path is the native reference. See LICENSE.
- backbone.py holds the factorized and selective paths. certified compacts unresolved comparisons. Its guarantee is relative to the same factored scalar gate. It can be slower than a dense gather.
- boundary.py implements the uniform-subset majority, the full boundary, duplicate center reduction and deterministic controls. The median probability calculation concerns one layer and one channel. It does not certify a final label.
- residual.py fits a linear readout on frozen spike counts. The classifier path is retained. The correction uses real-valued arithmetic.
- data.py also accepts a preprocessed NPZ with float x [examples,points,3], integer y [examples] and Boolean test [examples]. Split by the underlying object before supplying augmented variants to avoid validation leakage.
- results/eval/scores.npz stores labels, object indices and logits. results/blocks and results/direct store per-block base and corrected logits. All comparisons concern the included checkpoint.
- In paper/ run pdflatex main, bibtex main, pdflatex main twice, or tectonic main.tex. All necessary figures and style files are included. The official template is from https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip . The PDF was rendered with Tectonic. All figures are typeset by LaTeX. See paper/BUILD.md. The text does not automatically update if experiments change.

