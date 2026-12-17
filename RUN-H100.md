# H100 run guide

Use one Linux allocation with an H100 80 GB or H100 NVL, Python 3.11 to 3.13, a CUDA driver, Bash and persistent storage. Run inside the checkout. By default the launcher uses one GPU. It starts no cloud services. A fresh run installs into a local virtual environment. A PyTorch CUDA image with working torch 2.6 or newer avoids a second torch installation. The fallback installs torch 2.8.0 for CUDA 12.6. Keep at least 150 GiB free as a planning allowance for archives, extracted data, model states, logs and results. Actual use depends on the filesystem. Avoid ephemeral storage.

## Split across N H100s

Run this once on a single Linux host with N matching H100s assigned to you. Replace 4 with the number of GPUs. The plan command is optional.

~~~bash
N=4
bash h100_all.sh plan --gpus "$N" --energy
bash h100_all.sh full --gpus "$N" --energy
~~~

Only use `--energy` if each GPU is exclusively assigned to this study. A single coordinator assigns one experiment to each free GPU. It respects the order in `CUDA_VISIBLE_DEVICES`, including scheduler IDs. Avoid launching a second coordinator, a shell loop per card or torchrun. Model batch sizes, seeds and the optimizer schedule stay unchanged. The first downloads warm the shared inputs. Classification runs have priority. Dense and control arms can run concurrently once their own inputs are ready. The three-seed profile waits for all native checkpoints of its dataset. Expect some idle devices during startup and as the queue empties.

Use `bash h100_all.sh main --gpus "$N" --energy` for the shorter classification schedule. To switch from an existing single-GPU job, stop that launcher and its workers cleanly and keep the same data, run and report directories. Resume the full schedule with `bash h100_all.sh resume --gpus "$N" --energy`. You can change N on restart. Completed fits and checkpoints from completed epochs are reused when compatible. If only one GPU is visible, leave off `--gpus` for the serial path.

The terminal lists job starts and completions. Each job has its own log in `reports/paper/logs/`. Run `bash h100_all.sh status` in a second terminal. The job log records the GPU slot per task. Subprocess time sums across workers, so it can exceed elapsed wall time. It excludes unused allocated GPUs. Only the coordinator writes the final audit and `reports/paper/ssg-evidence.zip`. Wait for all workers to stop before running a separate pack.

For Slurm, request a single node with N GPUs and **one task**. From the checkout, adapt the time limit, CPUs and RAM to your partition.

~~~bash
N=4
sbatch --nodes=1 --ntasks=1 --gpus="$N" --cpus-per-task="$((4*N))" \
  --mem="$((24*N))G" --time=24:00:00 --output=ssg-%j.log \
  h100_all.sh full --gpus "$N" --energy
~~~

## One H100

~~~bash
bash h100_all.sh full --energy
~~~

Use this command only on an exclusive physical GPU. Omit `--energy` on a shared GPU or MIG slice. The counter is optional and a failed counter is reported. The flag never changes training. There is no external logger, token, pretrained model or manual checkpoint step. Automatic downloads require outbound HTTPS to the sources below. Do not launch a second copy in the same directories.

The full schedule is **582 fits at 300 epochs plus 15 refits**. That is 174,600 epochs before refits. In serial mode, the first sequence evaluates native accuracy and every frozen-head diagnostic before training alternative networks. A single allocation may need multiple restarts. Use a persistent job environment or a scheduler. No GPU-hour estimate is inferred from device specifications.

## Inspect or start smaller

| Command | What it does |
| --- | --- |
| `bash h100_all.sh plan` | Prints job counts and arms without downloads or training |
| `bash h100_all.sh check` | Fetches and validates all seven settings, exercises a discarded training update for each classifier and checks the two segmentation datasets |
| `bash h100_all.sh first --energy` | Runs OBJ-BG seed 0 with all core checks and writes an early return ZIP |
| `bash h100_all.sh main --energy` | Runs 15 native fits and 15 refits, detailed controls on frozen features, reproducibility checks, routing, timing and shifts |
| `bash h100_all.sh full --energy` | Runs everything including scan preprocessing, alternative networks, grouped pooling and dense prediction |
| `bash h100_all.sh resume --energy` | Replays the full schedule using the original settings. Completed models are reused |
| `bash h100_all.sh status --hourly-rate 3.19` | Counts available records and calculates the cost of recorded stage time at a supplied price per hour |
| `bash h100_all.sh audit` | Checks IDs, estimates, method locks, settings, folds, timing and coverage. Missing and invalid records return an error |
| `bash h100_all.sh pack` | Writes an audited archive of completed rows after a partial or stopped run |

The first, main and full commands overlap intentionally. Running them in this order reuses the earlier work. The full command alone includes both shorter schedules. To run two settings only, use `bash h100_all.sh full --datasets objbg m40 --energy`. A restricted audit also needs the matching dataset list. Run an unrestricted audit and pack at the end to cover all seven. Use `--fail-fast` to stop at the first error. By default unrelated jobs continue after a single failure. Check `reports/paper/logs/` for the exact stage and seed. Completed epochs restore model, optimizer, learning rate and saved random state on restart. Timing and interrupted frozen probes restart at their own record boundaries. Engine and software versions, sampling and filenames must match. Never delete a previous run to resolve a mismatch.

For an existing matching checkout, use the same working directory or pass the paths consistently to all commands.

~~~bash
bash h100_all.sh full --data /workspace/data7 --out /workspace/runs/recovery \
  --evidence /workspace/runs/evidence --reports /workspace/reports/paper --energy
~~~

With Slurm, request a single exclusive GPU and set the time to the permitted partition limit. Adapt the resource flags to the cluster. Run from the checkout. Submit again after a time limit with the same paths and flags. Do not override the scheduler's GPU assignment.

~~~bash
sbatch --gpus=1 --cpus-per-task=8 --mem=64G --time=24:00:00 \
  --output=ssg-%j.log h100_all.sh full --energy
~~~

## Inputs

| Key | Protocol | Source |
| --- | --- | --- |
| objbg | ScanObjectNN OBJ-BG, 2,309 train and 581 test | [Official archive](https://hkust-vgd.ust.hk/scanobjectnn/h5_files.zip) |
| objonly | OBJ-ONLY without background, 2,309 and 581 | Same archive, main_split_nobg |
| pb | PB-T50-RS, 11,416 and 2,882 | Same archive, augmentedrot_scale75 |
| m40 | ModelNet40, 9,843 and 2,468 | [Pinned resampled coordinates](https://huggingface.co/datasets/Pointcept/modelnet40_normal_resampled-compressed/tree/e8c65cbfb3a8f38d291f26144a3c2d0b5b429616) |
| m10 | ModelNet10, 3,991 and 908 | Same coordinates with the ten-class file lists |
| part | ShapeNetPart, 2,048 XYZ points and known category | [Pinned HDF5 files](https://huggingface.co/datasets/larryshaw0079/ShapeNetPart/tree/005709c8d65118ac332bafcf511a91ff339d57ff) |
| s3dis | S3DIS Area 5, stored 4,096-point blocks | [Pinned blocks and room index](https://huggingface.co/datasets/cminst/S3DIS/tree/13c9e6c1ba5508228fe4329d3adfa1cbbc90f731) |

Print the literal download URLs with `python3 benchmark_data.py --links`. The scan reader uses verified byte ranges and checks the hashes of the six HDF5 members. If a proxy drops byte ranges, supply the original local ZIP with `--scan-zip /path/to/h5_files.zip` or place it at `data7/raw/h5_files.zip`. The ModelNet and S3DIS archives and all nine ShapeNetPart files have fixed sizes and SHA-256 digests in the source. Cached inputs are reused. Add `--offline` after setup and a successful check on a networked node. Dataset licenses and access conditions remain with the providers.

## Training matrix

| Family | Fits | Matched comparison |
| --- | ---: | --- |
| Native | 15 | Five classification settings, seeds 0, 1, 2. Separate full refit at each locked epoch |
| Sampling | 36 extra | Three scan settings by three seeds by four additional validation fits, with native FPS reused |
| Gradient, recurrence and compute | 270 | Per setting and seed, 18 distinct routes, durations, thresholds, leak, analog, reduced batch and repeated graph arms |
| Neighborhood | 75 | k of 10 or 40 against 20, fixed XYZ, partially fixed graph and spatial tie resolution |
| Global pooling | 60 | Four routes through a pointwise MLP with global max |
| Additional | 90 | Consistency regularization, matched two-step surrogate and four grouped pooling routes |
| Dense prediction | 36 | Two segmentation settings by three seeds by six arms |

The 33 distinct holdout controls per classification setting compare with the *selection* checkpoint trained on the same data. Full-data refits are reported separately. The grouped MLP samples 128 centers after the shared permutation and gathers their 32 nearest XYZ neighbors. It uses relative coordinates, shared pointwise layers, then a local max and a global readout. The four routes place the gate after the max, choose the first maximizing bit, distribute the derivative over ties, or select the bit of the largest current. It is a controlled transfer experiment. The consistency arm trains on two point orders with a symmetric distribution penalty. It costs two passes and changes the training batch seen by batch normalization.

## What to inspect

| Question | Evidence in the return archive |
| --- | --- |
| Did the chosen method improve accuracy? | `decisions.csv`, `primary_tests.csv`, `paired.csv`, `class_effects.csv`, `clean_summary.csv`. Report the actual selected head including zero correction |
| Is the position-channel pairing informative? | The fixed positive-gain joint map versus equal-width products, centered covariance, three independently permuted fits, first moments, pre-spike currents and three grid resolutions |
| Is the gain a property of the learned weights? | `interventions.csv` replaces the paired feature by its product of marginals, does so for one layer at a time, or permutes assignments with the head held fixed. This differs from refitting each control |
| Which layers and thresholds matter? | Single-layer and leave-one-out fits, `dynamics.csv`, `validation_grid.csv`, `controls.csv` and the holdout rows of `paired.csv` |
| Is the model order-sensitive? | `order_bits.csv` and `repeat_tests.csv` compare ten full permutations. They include a separate ten-pass logit average. Three nested draws each at 256, 512 and 768 points use no padding. Native evaluation uses 1,024 |
| Does it tolerate changes to the cloud? | `stress.csv` and `stress_summary.csv` cover 34 fixed settings per classifier, including mixed shifts. Include failures and the worst severity. These are custom interventions |
| Does skipping a head really save time? | `profile_decisions.csv`, `profile_timing.csv`, `routing.csv`, `replay_exact.csv` and `replay_controls.csv` separate masked replay, execution and the paired agreement bound |
| Where does the time go? | `stage_timing.csv` measures kNN, projection with normalization, gather, aggregation, threshold, classifier and spatial readout with CUDA events. It includes dispatch gaps. Use the uninstrumented wall-clock totals in `timing.csv` for speed comparisons |
| What is the energy cost? | Inspect `checks/energy_status.csv`, `energy.csv`, `control_energy.csv` and `profile_energy.csv`. Report board energy only if counters were measured on exclusive hardware. Logical bytes in `work.json` do not measure DRAM traffic |
| Does it transfer to segmentation? | `dense_summary.csv`, `dense_breakdown.csv` and `dense_intervals.csv` cover spatial, global, shuffled, one-step, four-step rate and unrolled graphs. Room labels index overlapping blocks |

The four primary comparisons are locked versus native, fixed joint versus fast, fixed joint versus the independent product, and regularized versus ordinary. The two-sided sign randomization swaps the two predictions together across seeds for each stored row. The null assumes independent exchangeable signs given magnitudes. Holm correction always uses the full family of 20 comparisons. Read final adjusted values only when all 20 exist. Paired bootstrap intervals condition on the fitted networks. PB variants can share source objects, so row-wise inference there is descriptive. Secondary comparisons are exploratory. Segmentation intervals use 10,000 draws of shapes within category or whole Area 5 rooms with all models and seeds aligned. Three training seeds cannot characterize every source of uncertainty.

## Return the evidence

The file to share is **reports/paper/ssg-evidence.zip**. Keep `runs/` and `data7/` on persistent storage. The archive includes the audit, numeric predictions, training histories, manifests, timing, CSV and LaTeX summaries. It omits checkpoints, raw point clouds, arbitrary files and terminal logs. The companion SHA-256 file verifies transfer. A complete unrestricted run has 1,476 required records in `checks/audit.csv`. Only `complete_seven_settings: true` in `checks/coverage.json` signals full coverage. Energy availability is reported separately. If the audit detects inconsistent results, it leaves the earlier ZIP unchanged. Inspect the failing row before trusting or packaging the run.

To perform the source-level checks in the project environment use `.venv/bin/python -m unittest -v test_recovery test_h100 evidence.test_suite`. These tests use small synthetic inputs. They cannot certify GPU accuracy, runtime or energy efficiency. See [STUDY.md](STUDY.md) for the exact intervention magnitudes and [RECOVERY.md](RECOVERY.md) for preprocessing.
