# Run the experiments on an A100 40 GB, an H100 80 GB, or both

**For all seven settings with the previous baseline scores reused, follow [BENCHMARKS.md](BENCHMARKS.md).** This page covers optional classification replication and includes baseline training.

These commands use Bash on a Linux GPU server. You can start them over SSH. Run from the repository root, use persistent disk, and keep one writer per output directory. The experiments start from scratch. A first run trains the native backbone once and evaluates the projected and corrected paths on that same checkpoint.

## 1. Install once per host

```bash
git clone https://github.com/pacificblaster1708/spatial-spiking-gate.git
cd spatial-spiking-gate
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
bash setup.sh
source .venv/bin/activate
python -c "import torch; print(torch.__version__,torch.version.cuda); print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
```

If you extracted the research ZIP, go directly into its root and start at `nvidia-smi`. Setup expects Python 3.11 or 3.12 and an NVIDIA driver compatible with your installed PyTorch. In a new shell activate the environment again. On a managed cluster retain the scheduler's assigned GPU visibility. If your host shows both cards, the example below assumes CUDA index 0 is the A100 and index 1 is the H100. Verify the order or substitute the corresponding GPU UUID for the index. On separate one-GPU hosts use visible index 0 on each.

## 2. Prepare the data once

For matching a pre-sampled experiment, supply the resampled ModelNet folder containing the ten-class train, test and shape-name lists.

```bash
python prepare.py text10 --source /path/to/modelnet40_normal_resampled --out data/m10.npz
```

For a standalone run with the same sampling procedure as the bundled pilot, use this alternative instead. The script downloads the Princeton mesh archive, checks its hash and creates a deterministic 1,024-point cache.

```bash
python prepare.py mesh10 --download --out data/m10.npz
```

Use only one of these commands per filename. The two samplers are different experimental protocols. When using two servers, copy the exact same NPZ and use the same code revision on both. Compare `sha256sum data/m10.npz` on the two machines before training. For 40 classes use `python prepare.py text40 --source /path/to/modelnet40_normal_resampled --out data/m40.npz`, then change the dataset, class count and output directory together.

## 3. Pick the hardware plan

| Plan | Training batch | Evaluation batch | Precision | Default training |
| --- | ---: | ---: | --- | --- |
| A100 40 GB | 32 | 8 | FP32 | 1,024 points, 300 epochs |
| H100 80 GB | 32 | 8 | FP32 | 1,024 points, 300 epochs |

The batch size stays fixed for a fair comparison. The repeated-time model and its matched control cap the training batch at 8. The consistency run processes two views per training object. These are starting settings. GPU capacity and throughput are measured on your machine. The launcher checks the visible GPU model, then runs saved-score checks, a small synthetic smoke test and one actual-shape synthetic training step for the requested arms before the long run.

### A. A100 40 GB only

```bash
export CUDA_VISIBLE_DEVICES=0
python launch.py --gpu a100 --suite first --data data/m10.npz --classes 10 --out runs/m10_a100 --batch 32 --eval-batch 8
python launch.py --gpu a100 --suite all --data data/m10.npz --classes 10 --out runs/m10_a100 --batch 32 --eval-batch 8
```

### B. H100 80 GB only

On a single H100 host the example uses visible index 0. On a host with both cards substitute the actual H100 index.

```bash
export CUDA_VISIBLE_DEVICES=0
python launch.py --gpu h100 --suite first --data data/m10.npz --classes 10 --out runs/m10_h100 --batch 32 --eval-batch 8
python launch.py --gpu h100 --suite all --data data/m10.npz --classes 10 --out runs/m10_h100 --batch 32 --eval-batch 8
```

The second command in A or B reuses the first checkpoint and starts the other primary comparisons before the rest of the grid. Stop after the first command if you want to inspect the accuracy comparison first. Use `--suite core` for nine fits, `--suite accuracy` for eighteen, or `--suite all` for 78. A full study has 23,400 training epochs per dataset. Add `--dry-run` to print commands without training.

### C. Both GPUs in parallel, one three-seed study

Use this plan instead of A and B if you want the study split across the cards. Run one command in each terminal after activation. The H100 handles two seeds and the A100 one. Every comparison within a seed stays on the same card. You do not need distributed training.

**Terminal 1 on the A100**

```bash
CUDA_VISIBLE_DEVICES=0 python launch.py --gpu a100 --suite all --seeds 0 --data data/m10.npz --classes 10 --out runs/m10_part_a --batch 32 --eval-batch 8
```

**Terminal 2 on the H100**

```bash
CUDA_VISIBLE_DEVICES=1 python launch.py --gpu h100 --suite all --seeds 1 2 --data data/m10.npz --classes 10 --out runs/m10_part_h --batch 32 --eval-batch 8
```

For a first check on both devices, replace `--suite all` with `--suite first` in both commands and keep the explicit seed lists. Repeat with `--suite all` to continue. On two separate servers copy the output directories to the same machine before combining them.

**After both jobs finish**

```bash
python combine_runs.py runs/m10_part_a runs/m10_part_h --out reports/m10_all
```

The tool validates the dataset fingerprint, split indices, training settings, arm sets and seed IDs. It builds a fresh summary directory with accuracy tables, paired intervals and device labels in the timing and training tables. Resume training in the original folders. Compare latency, throughput and energy separately by GPU. A mixed-device experiment cannot separate a device effect from a seed effect. For hardware comparisons run the same seed on both cards and retain separate reports.

## 4. Read the results

Open `scores.csv` in the run folder. For training `native`, compare the inference rows `base` (dense recurrence), `factor` (same weights with simplified execution) and `joint` (factored execution plus spatial readout). `oa` is overall test accuracy in percent and `macro` is mean class accuracy. Read `vs_native.csv` for the change in percentage points and counts fixed and harmed. `across_seeds.csv` gives the mean and sample standard deviation. Check the number of completed seeds. The validation-selected choice is in `validation_choices.csv`. Keep the eight-group and seed-ensemble results separate from the primary single-pass experiment.

## 5. Interruptions, memory and profiling

- Run inside `tmux` or your cluster's batch job so a lost SSH session does not kill training. Follow progress with `tail -f runs/m10_a100/console.log`, substituting the correct output directory.
- Repeat the identical command to resume. Each arm keeps `last.pt` with optimizer, schedule, history and RNG state. `best.pt` is selected on validation. Completed reports are skipped.
- Check `checks/preflight/training.csv` for measured peak allocated bytes. If you run out of GPU memory, use `--batch 16 --eval-batch 4` with fresh roots on both cards. Keep training batch and learning rate matched across arms. The host also needs memory for the ridge solve. Allow 32 GB or more system RAM per worker for large datasets.
- Add `--energy` to the core, accuracy or all launcher only when a physical NVML counter is available and the board is idle. It is optional. Energy results include other consumers on the board. Do not report a missing reading as zero.
- A GPU family mismatch stops early. Check `CUDA_VISIBLE_DEVICES` and the visible names. If you are in a managed environment, set no new visibility variable and use the single GPU allocated by the scheduler.

