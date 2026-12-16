# Where Spikes Occur

## Start here on one H100

**[Original training, full-data refit, and same-checkpoint comparisons](RECOVERY.md)**

From this checkout inside the GPU allocation, use the existing Python environment.
On a fresh host first run `bash setup.sh`. Keep the GPU visibility assigned by Slurm.

```bash
git pull --ff-only
bash h100_first.sh
```

This launches **OBJ-BG, seed 0 only**. It verifies the raw XYZ files, samples 1,024 of
2,048 points by farthest-point sampling, runs one disposable training step, and uses
the four-step recurrent backbone for SGD. It selects the epoch and readout using
training data alone, then trains from scratch on all 2,309 official training objects
up to the locked epoch. Use `bash h100_first.sh --protocol holdout` for a single
fit or `bash h100_first.sh --check-only` to stop after the disposable update.
Run the same command to resume. Existing seven-setting runs remain separate.

`python report_recovery.py` shows progress. The default experiment saves a
[deployment bundle and a shareable results archive](RECOVERY.md#outputs) in
`runs/recovery/objbg-native-fps-shuffled-s0/full/`.
The historical **85.89%** is a comparison target. This repository has no completed
H100 result for the new training protocol yet.

## Earlier seven-setting study

**[Dataset links, file preparation and two-GPU commands](BENCHMARKS.md)** | [Previous scores](historical.csv) | [LaTeX paper](paper/main.pdf)

The earlier runner uses the matched-gradient classification arm and normalized first-point scan inputs. It covers ModelNet10, ModelNet40, ScanObjectNN OBJ-BG, OBJ-ONLY and PB-T50-RS, ShapeNetPart and S3DIS Area 5. It reuses the historical scores and schedules seven new fits per seed. With both GPUs, run the A100 and H100 training lines in separate terminals after preparing data once.

    bash setup.sh
    source .venv/bin/activate
    python benchmark_data.py --root data7
    python benchmark_data.py --root data7 --check-only

    # Terminal 1, A100 40 GB
    CUDA_VISIBLE_DEVICES=0 python new_study.py --gpu a100 --seeds 0 --data data7 --out runs/new_a100

    # Terminal 2, H100 80 GB
    source .venv/bin/activate
    CUDA_VISIBLE_DEVICES=1 python new_study.py --gpu h100 --seeds 1 2 --data data7 --out runs/new_h100

    # Once both finish
    python scoreboard.py runs/new_a100 runs/new_h100 --out reports/all_seeds

Check the visible GPU order first. The device numbers above assume both GPUs are on one host. The historical scores are comparison targets. See the paper for the earlier study design. The recovery run above has a separate protocol and results directory.

## Optional replication with baseline retraining

The remaining instructions describe the separate classification ablations. Skip this section for the seven-setting study.

**[GPU setup and run instructions](GPU_RUN.md)** | [Paper](paper/main.pdf) | [LaTeX and TikZ](paper/BUILD.md) | [Ablations](ABLATIONS.md) | [Verification](VALIDATION.md)

### A100 40 GB and H100 80 GB

Start with one native fit. This trains seed 0 for 300 epochs and compares the dense, projected and spatial paths at identical weights. After preparing data and activating the environment, choose the command matching the visible GPU.

    python launch.py --gpu a100 --suite first --data data/m10.npz --classes 10 --out runs/m10_a100
    python launch.py --gpu h100 --suite first --data data/m10.npz --classes 10 --out runs/m10_h100

For all 78 fits change the suite to **all** and reuse the same output directory. If both GPUs are available, [the two-terminal plan](GPU_RUN.md#c-both-gpus-in-parallel-one-three-seed-study) splits seeds across the devices and combines the reports. Use separate output folders for each GPU. The planned GPU study has no measured result yet.

Use this folder as your working directory. Keep it on persistent storage. The full study starts from random initialization and uses the four original graph blocks and temporal classifier. No pretrained checkpoint is required. The supplied pilot checkpoint is for the smaller replication in [PILOT.md](PILOT.md). The paper is [paper/main.pdf](paper/main.pdf).

**Primary endpoint.** Compare `native / joint` against `native / factor` at the same weights. Compare `native / factor` against `native / base` separately to measure execution differences. These three rows isolate the accuracy and runtime effects of the two interventions. For a first run, finish native seed 0 before committing to the full grid. Keep the full 1,024-point evaluation separate from the eight-block experiment.

### 1. Set up on Linux

Use Python 3.11 or 3.12, a GPU-enabled host and a writable working directory. A GPU cloud image with PyTorch already installed is convenient. Allow at least 20 GB of free disk per study beyond the Python environment and source data. A machine with 32 GB or more host RAM is recommended for full ridge calibration. The GPU and host memory budgets are separate.

```bash
nvidia-smi
bash setup.sh
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0
python audit.py
python checks.py
```

Setup uses a local virtual environment and reuses a working PyTorch CUDA installation. If missing it requests the PyTorch 2.8 CUDA 12.6 wheel. Use a compatible GPU wheel for your driver. A CPU wheel cannot run the main launcher. If your GPU platform already provides Python and a compatible CUDA torch, you can instead install the small extras in that environment with `python -m pip install numpy h5py nvidia-ml-py`. No PyTorch Geometric, compiler, cloud service key or tracking account is needed. `requirements.txt` pins the original pilot's core library versions. `.venv/packages-used.txt` records setup packages.

### 2. Prepare one dataset

Use the same pre-sampled XYZ files across methods to compare with your own training protocol. Run only the applicable command. Set the source to the directory containing the split lists, without a trailing dataset subfolder. No private data or benchmark downloads are embedded.

```bash
# Pre-sampled ModelNet10 or ModelNet40. Choose the matching split lists.
python prepare.py text10 --source /path/to/modelnet40_normal_resampled --out data/m10.npz
python prepare.py text40 --source /path/to/modelnet40_normal_resampled --out data/m40.npz

# Alternative reproducible ModelNet10 sampler used for the paper. Requires internet.
python prepare.py mesh10 --download --out data/mesh10.npz

# Or use a local copy of the same official archive
python prepare.py mesh10 --source /path/to/ModelNet10.zip --out data/mesh10.npz

# Optional real scans. Point at the directory containing both HDF5 files.
python prepare.py scan15 --variant pb --source /path/to/h5_files/main_split --out data/scan15.npz
```

The pre-sampled layout requires `modelnet40_train.txt`, `modelnet40_test.txt`, `modelnet40_shape_names.txt` and category folders. Ten-class runs use the corresponding `modelnet10_*` lists. Your source code references [the Stanford resampled archive](https://shapenet.cs.stanford.edu/media/modelnet40_normal_resampled.zip). Use your existing copy if the host is offline. The converter takes the first 1,024 XYZ rows and normalizes each shape. It does not substitute a filtered 40-class split for a missing 10-class split. The mesh command verifies the Princeton archive SHA-256 before sampling. The mesh and resampled protocols can yield different scores. Use a new output path for each conversion.

ScanObjectNN PB uses `training_objectdataset_augmentedrot_scale75.h5` and its test counterpart. The `standard` variant uses `training_objectdataset.h5` and its test counterpart. Training and test remain separate. The default 10% validation split is stratified by row. For augmented datasets, variants of one underlying object can land on both sides of this internal split. Treat PB validation as exploratory unless object IDs are available to enforce a grouped split. A custom NPZ must contain finite float XYZ `x[B,N,3]`, integer `y[B]` starting at zero and Boolean `test[B]`. All partitions must include all classes.

### 3. Start with an accuracy run

For the commands below select the prepared file and number of classes. Use a separate run directory per dataset. To use the downloaded paper data set `DATA=data/mesh10.npz` and `ROOT=runs/mesh10`.

```bash
DATA=data/m10.npz
ROOT=runs/m10
C=10
python run.py --suite smoke --out "$ROOT/checks/smoke"
python run.py --suite preflight --classes "$C" --out "$ROOT/checks/preflight"
python run.py --data "$DATA" --classes "$C" --arms native --seeds 0 --out "$ROOT"
```

The standalone smoke suite trains every configuration on small synthetic inputs. Preflight performs one backward pass and a validation batch per configuration using the requested point count and batch size. Inspect `checks/preflight/training.csv` for peak allocated bytes. Neither is a benchmark. Every full run is FP32. TF32 is disabled to reduce changes near distance ties and spike boundaries. Use a single visible GPU. Preflight cannot guarantee memory use throughout training. On OOM try `--batch 16 --eval-batch 4` on the launcher in a fresh output directory. Keep batch settings matched across comparisons. Do not change precision between methods.

### 4. Run all experiments

```bash
python launch.py --data "$DATA" --classes "$C" --out "$ROOT" --suite all
```

The same command resumes after interruption and skips completed jobs. It runs the three core arms at all three seeds first, then adds the remaining arms. The full grid is **26 configurations × 3 seeds × 300 epochs = 23,400 training epochs per dataset**. Runs are sequential. No time estimate is assumed. For a smaller commitment use `--suite core` (9 fits), `--suite accuracy` (18 fits) or `--seeds 0`. These share the same completed jobs if their settings match. Use `--dry-run` for a command preview. Avoid two simultaneous writers to the same output directory.

```bash
# Independent studies, launched separately
python launch.py --data data/m40.npz --classes 40 --out runs/m40 --suite all
python launch.py --data data/scan15.npz --classes 15 --out runs/scan15 --suite core
```

Run the launcher with `--energy` to add optional full-device NVML measurements after the other work. The meter needs a physical device with a readable cumulative energy counter. A missing counter raises an error and preserves results already written. Use an idle, exclusive GPU. An allocated GPU partition or other processes can invalidate energy comparisons. The meter covers native, projected recurrent, projected static, certified and corrected inference. It does not measure the system wall outlet. Runtime measurements synchronize CUDA, include the graph and classifier, and exclude data loading and host transfers. See [ABLATIONS.md](ABLATIONS.md) for the exact comparisons.

### 5. Read, resume and predict

- `training.csv` gives validation-selected epochs, total training seconds and peak allocated training bytes. `profiling.csv` gives batch sizes, inference medians, P95 latency and throughput. The per-job JSON retains raw timing samples.
- `scores.csv` gives overall and macro accuracy, fixes, harms and paired 95% intervals against the stated within-checkpoint reference. `vs_native.csv` uses the dense native model of the same seed. `per_class.csv` exposes concentration in individual classes. Percentages use a 0–100 scale.
- `across_seeds.csv` gives mean and sample SD. `validation_choices.csv` records the winner within each fit, including its inference budget. `paired_ci.csv` resamples seeds and objects jointly against native. `seed_ensembles.csv` averages logits across available seeds and costs multiple trained models. Counts must match the intended seed budget before reporting. One seed measures only object uncertainty.
- Each `seed_0/native/`-style directory contains configuration, machine metadata, best weights, resumable optimizer and RNG state, training history, validation grid, per-object test logits, timing and report. The root manifest binds cache and source hashes. A changed experiment requires a fresh output directory. Repeating an interrupted evaluation restarts that evaluation. Training resumes at the last complete epoch. Hardware-level reproducibility across devices is not guaranteed.
- `controls.py` stores aligned and shuffled spatial comparisons for spiking and continuous models under each corresponding `spatial_controls/`. `diagnostics.py` writes permutation changes, neighbor reads, logical operation counts and paired timings to `native/probes.json`. The eight-group density adaptation results are in `blocks/refresh/partition.json`.
- `results/` is the bundled CPU pilot only. New GPU runs never overwrite it. The manuscript does not update from new CSVs automatically. Record all seeds and keep comparisons fixed in advance. The test results of other arms are descriptive.

```bash
# Rebuild summaries after a partial run
python summarize.py "$ROOT"
python compare.py "$ROOT"

# Use one model, with the same normalized input size used for its selected path
python classify.py "$ROOT/seed_0/native" object.npy --arm joint
python classify.py "$ROOT/seed_0/native" object.npy --arm base

# Inference from the included 128-point pilot, using 8 disjoint groups
python predict.py object.npy --blocks 8 --correction results/refit/joint.pt
```

Input is a normalized XYZ array of shape [N,3] or [B,N,3]. `classify.py` defaults to the validation-locked branch. The returned class ID follows the order of your shape-name list. Use `predict.py` for the older pilot layout.

### Paper and checks

The source under `paper/` builds with `tectonic main.tex` from that directory. All seven illustrations compile directly from LaTeX, TikZ and PGF. The numeric inputs are included. See [the build guide](paper/BUILD.md). To regenerate only the numeric inputs from the original pilot cache, run `python export_tex_data.py data/mesh10.npz` from the repository root. The signed examples check the point contributions against the saved scores. `python test_resume.py` runs an offline interruption and continuous-control test. `python run.py --suite smoke --device cpu --out runs/cpu_smoke --threads 2` tests the full small workflow without a GPU. See [VALIDATION.md](VALIDATION.md) for what was actually executed.
