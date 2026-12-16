# Accuracy-first SSG on one H100

Start with **ScanObjectNN OBJ-BG, seed 0**. This is the largest gap in the earlier five classification settings. The historical four-step result is 85.89%. On 581 test objects, 499 correct rounds to 85.89% and 500 correct gives 86.06%. A new result needs to be measured.

## First run

Use the existing Linux checkout in a GPU allocation. Keep the scheduler's GPU visibility. The H100 80 GB and H100 NVL use the same settings. No checkpoint, extra CUDA extension or new environment is required if the previous study ran here.

```bash
git pull --ff-only
bash h100_first.sh
```

On a fresh host, clone the [repository](https://github.com/pacificblaster1708/spatial-spiking-gate), enter the checkout and run `bash setup.sh` once inside the GPU allocation. The launcher activates `.venv` when present. It uses `data7` and `runs/recovery` by default. To use other persistent storage, append `--data /path/to/data7 --out /path/to/runs`.

The command checks the files, runs one disposable real forward/backward update, then starts training. It does **one seed on one dataset**. The default `full` protocol has two fits. No prior baselines, other seeds or other datasets are scheduled automatically.

| Stage | Objects used | What it decides |
|---|---:|---|
| Selection | 2,079 train, 230 validation | Train 300 epochs. Keep the first epoch with highest native validation accuracy. Fit and compare the readouts on that checkpoint. |
| Lock | Validation only for decisions | Save epoch, ridge strengths, gains and selected path before test prediction. Validation ties prefer the fast uncorrected path, then the native path. |
| Full refit | All 2,309 official training objects | Restart from the same seed, keep the original 300-epoch cosine horizon and stop at the locked epoch. Refit the readout coefficients using the locked hyperparameters. |
| Test | 581 official test objects | Score all prespecified paths on the same final weights. Use the locked choice for the primary result. |

For a cheaper **single fit**, use `bash h100_first.sh --protocol holdout` instead. It evaluates the validation-selected checkpoint trained on 2,079 objects. Pick the protocol before examining test results. A full run costs 300 plus the selected number of training epochs, up to 600.

- `bash h100_first.sh --check-only` stops after the real update, without training a checkpoint.
- `bash h100_first.sh --validation-only` stops after the lock. Continue with `bash h100_first.sh`.
- Repeating an interrupted command resumes from the last complete epoch. Completed results print without retesting. A changed training configuration, source digest or input in the same directory is rejected. Use a new `--out` when changing the code or training budget.
- Run `python report_recovery.py` in another shell. It estimates remaining SGD time in the current stage from the last ten epoch durations. Validation, fitting corrections and I/O are extra. Append `--protocol holdout` for that protocol.

For Slurm, submit from the checkout using the cluster's normal H100 resource request. An example for installations that use the H100 GRES name follows. Supply your local partition, account and wall-time flags if required.

```bash
sbatch --gres=gpu:h100:1 --cpus-per-task=8 --mem=48G --output=ssg-%j.log h100_first.sh
```

## Inputs and original recipe

The runner reads the original [ScanObjectNN release](https://hkust-vgd.ust.hk/scanobjectnn/h5_files.zip). It checks local raw files first, then `data7/raw/h5_files.zip`, then HTTP ranges when download is enabled. Only the two required members are fetched. The launcher enables downloading. `python recover.py` alone requires `--download` for missing data. A full local archive can be supplied with `--scan-zip /path/to/h5_files.zip`. For compute nodes without internet, stage the data once on a network-enabled node with shared storage.

```bash
python recovery_scan.py --data data7 --datasets objbg
# Optional, when preparing the other two scan settings
python recovery_scan.py --data data7 --datasets objonly pb
```

Every official HDF5 file is checked by SHA-256. A mismatched file is preserved and training stops. Normalized NPZ files cannot recover the raw coordinates. Cached FPS indices are keyed by raw XYZ and sample count under `data7/ssg_fps/`. The manifest records the actual sampled input digest and exact split IDs are archived. These runs leave `runs/new_*` untouched.

| Key | Input | Official train / test | Historical OA |
|---|---|---:|---:|
| `objbg` | `main_split/*_objectdataset.h5` | 2,309 / 581 | 85.89% |
| `objonly` | `main_split_nobg/*_objectdataset.h5` | 2,309 / 581 | 86.14% |
| `pb` | `main_split/*_objectdataset_augmentedrot_scale75.h5` | 11,416 / 2,882 | 78.14% |
| `m10` | `data7/m10.npz` from resampled ModelNet text | 3,991 / 908 | 94.93% |
| `m40` | `data7/m40.npz` from resampled ModelNet text | 9,843 / 2,468 | 92.38% |

The scan paths are relative to `data7/raw/h5_files/`. [Data preparation](BENCHMARKS.md) covers ModelNet. The reduced-resolution mesh pilot uses a different input distribution. The earlier ShapeNetPart and S3DIS scripts remain separate because the supplied training package only covered classification.

**What is preserved.** The native branch uses the original dynamic graph layers, max-before-spiking recurrence, adaptive thresholds and surrogate gradients. It uses 1,024 XYZ points, 20 neighbors, four steps, dropout 0.5 and FP32. Training uses batch 32, cross-entropy with 0.2 label smoothing and SGD with momentum 0.9 and weight decay 0.00001. The learning rate follows a cosine schedule from 0.1 to 0.001. Every training visit shuffles points and applies independent per-axis scales from [2/3, 1.5] and translations from [-0.2, 0.2]. The model sees only XYZ. Normals and foreground masks never enter the classifier.

**What is inferred or changed.** The original package supplied a ModelNet training command and a ScanObjectNN loader with two sampling branches. The exact historical ScanObjectNN command was unavailable. The default uses greedy FPS on all 2,048 raw scan points without re-centering or changing scale. This portable implementation starts at index zero and resolves ties by the lowest unused index. The previous pointops extension may resolve ties differently. ModelNet uses the first 1,024 points, centered and normalized to unit radius. One fixed point permutation per object replaces repeated random test permutations. No voting is used. The split is stratified within the training set with seed 112. PB validation is row-stratified and may include variants of a training object. Model selection never consults test accuracy.

## How accuracy and cost are measured

All options below share one backbone checkpoint within each protocol. The native training path stays intact. In the fast graph, an edge transform `A(x_j - x_i) + B x_i` becomes `A x_j + (B - A) x_i`. Apply the BN scale to the neighbor projection before maximization to handle negative scales. Compute each projection once per point and gather its neighbors. A scalar first-spike cutoff replaces four identical-current graph steps at inference. The temporal classifier still evolves its membrane and resets at every step. Its fast implementation evaluates the middle tanh formula for all membrane values because the two outer branches remain on the same side of the firing threshold. This shortcut is used only in inference.

| Path | What changes |
|---|---|
| `native` | Literal original model on the final checkpoint |
| `factor` | Factored graph and static graph threshold with original temporal head, used as a numerical diagnostic |
| `fast` | Factored graph plus the streamlined temporal head |
| `rate`, `xyz`, `additive` | Linear correction from mean spikes, position occupancy or both marginal features |
| `joint` | Original SSG joint spike counts in 27 trilinear spatial bins |
| `pool` | Correction from the already available 2,048 max and average pooled currents |
| `spatial_pool` | Pooled currents plus within-object position/spike covariance, balanced by training-only RMS norms |
| `rate_fixed`, `joint_fixed` | Always-on controls with ridge 0.3 and gain 0.5. These are excluded from selection. |

For each spatial bin and channel, the covariance is the mean of the bin weight times the spike minus the product of their separate means. This removes the contribution explained by occupancy and mean firing alone. Spatial coordinates are standardized inside the descriptor only. The original scale feeds the graph. Balancing is folded into the final linear map. No extra graph pass is required.

Ridge weights use only fitting rows. The validation grid uses regularization values 0.03, 0.3 and 3 and gains 0, 0.25, 0.5, 1, 2 and 4. Zero gain skips the correction entirely. The native model can win when it predicts more validation objects correctly. The report explicitly states whether the selected model uses a spatial correction. A win by a rate or pool control is evidence for that control. Use `joint_fixed_vs_rate_fixed` and `spatial_pool_vs_pool` to evaluate the spatial contribution.

Primary OA is the fraction of all test objects classified correctly. `legacy_mean_of_batch32_pct` reproduces the unweighted average over contiguous 32-object batches as a diagnostic. It gives the final small batch extra weight. The historical figures in [historical.csv](historical.csv) are descriptive targets from a different selection procedure. Only the new same-checkpoint scores support paired comparisons. The 95% intervals use 10,000 paired object resamples and do not quantify variation across training seeds. Report every seed and avoid choosing a method or epoch from the test table.

**Counted work per OBJ-BG object**

| Path | MACs | Reduction vs native |
|---|---:|---:|
| Native | 2,666,544,128 | 0% |
| Fast | 905,853,952 | 66.03% |
| Active joint | 920,217,088 | 65.49% |
| Active spatial_pool | 920,261,632 | 65.49% |

One dot-product term counts as one MAC. Counts include graph projections, pairwise kNN dot products, point projection, classifier, spatial products and active correction matrix. They exclude top-k selection, memory traffic, comparisons, reductions, point sampling, elementwise arithmetic and nonlinear functions. The primary claim requires **measured accuracy and measured speed**. No energy or wall-time reduction follows directly from these counts.

`cost.json` includes 10 warmups and 50 recorded trials per method for batches 1 and 8, interleaved in randomized order on identical device-resident inputs. Times cover the full classifier and any active correction with CUDA synchronization. File loading, offline FPS and host transfers are outside the timing loop. The report includes medians, p95, throughput, peak allocated bytes and individual samples. Inspect `native_vs_factor` and `factor_vs_fast` because finite precision and neighbor ties can change predictions.

## Outputs

The default directory is `runs/recovery/objbg-native-fps-shuffled-s0/`.

| File | Use |
|---|---|
| `manifest.json`, `splits.npz`, `preflight.json` | Inputs, configuration, code hashes, split IDs, first-step checks |
| `selection/locked.json`, `selection/validation.npz` | Frozen choices and validation logits |
| `selection/best.pt`, `selection/last.pt` | Selected training checkpoint and restart state |
| `full/history.jsonl`, `full/last.pt`, `full/final.pt` | Full training trace, restart state and refitted backbone |
| `full/report.json`, `full/cost.json`, `full/scores.npz` | Overall and macro accuracy, fixes and harms, bootstrap intervals, latency and per-object scores |
| `full/bundle.pt` | Standalone weights for the locked prediction path |
| **`full/details.tgz`** | Shareable metrics, manifests, logits, split IDs and traces. Excludes raw points and model weights. |

For one-fit evaluation use the `holdout/` subdirectory. Retain the weights separately on persistent storage. Load a bundle on preprocessed XYZ with the same input convention using the following code.

```python
from recovery_model import load_bundle

predict, metadata, choice = load_bundle(
    "runs/recovery/objbg-native-fps-shuffled-s0/full/bundle.pt", "cuda"
)
# xyz is a torch.Tensor shaped [batch, 1024, 3], sampled as recorded in metadata.
logits = predict(xyz)
```

## Subsequent runs

For a validation-only diagnostic, vary one factor at a time. The final line matches the earlier gradient, cached preprocessing and input order. An existing scan NPZ is used only for `legacy`. Otherwise the old converter is reproduced on raw files.

```bash
bash h100_first.sh --validation-only
bash h100_first.sh --validation-only --sampling first
bash h100_first.sh --validation-only --sampling legacy
bash h100_first.sh --validation-only --sampling legacy --order stored
bash h100_first.sh --validation-only --sampling legacy --order stored --training matched
```

To repeat the prespecified full protocol across all five classification settings and three seeds, use the following optional sequential loop. It resumes the existing seed-0 job and can be expensive. Estimate stage durations from the first run before launching the rest.

```bash
set -e
for dataset in objbg objonly pb m10 m40; do
    for seed in 0 1 2; do
        bash h100_first.sh --dataset "$dataset" --seed "$seed"
    done
done
python report_recovery.py
```

For offline implementation checks, run `python test_recovery.py`. These test gradients, sampling, hard-step parity, ridge refitting, restart behavior, fixed controls, locked evaluation and deployment round trips. They do not train a benchmark model.
