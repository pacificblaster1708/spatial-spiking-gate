# Run the new method on all seven settings

Use **new_study.py** for this study. It schedules five classification fits and two segmentation fits per seed. The three-seed schedule contains **21 new fits**. No dense native, ANN, previously measured graph or adaptive-view baseline is retrained. The optional older launch.py, run_all.sh and ablation suites still exist for separate replication experiments. They are unnecessary here.

## 1. Prepare the server

Use a Linux GPU environment with Python 3.11 or 3.12 and PyTorch with CUDA. From a fresh terminal, clone the repository or open your existing project. If you already have a clean clone, run `git pull --ff-only` inside it instead.

```bash
git clone https://github.com/pacificblaster1708/spatial-spiking-gate.git
cd spatial-spiking-gate
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
bash setup.sh
source .venv/bin/activate
python test_benchmarks.py
```

The test uses generated data in a temporary directory. It checks HDF5 conversions, pointwise gradient flow, metrics, a two-seed summary and the job list. No benchmark scores are produced by this test.

## 2. Dataset links and automatic preparation

Use datasets subject to their own terms. The repository does not distribute the benchmark archives. The links below distinguish the official projects from the files used by the preparation script. The script pins community mirrors to specific revisions, checks known SHA-256 values and checks sizes. The official ScanObjectNN ZIP has a size check and ZIP member CRC validation during extraction.

| Task | Source and downloadable files | Input used |
| --- | --- | --- |
| `m10` | [Princeton ModelNet](https://modelnet.cs.princeton.edu/) · [resampled XYZ archive](https://huggingface.co/datasets/Pointcept/modelnet40_normal_resampled-compressed/resolve/e8c65cbfb3a8f38d291f26144a3c2d0b5b429616/modelnet40_normal_resampled.tar.gz) | 10 classes, 3,991 training and 908 test objects |
| `m40` | [Princeton ModelNet40 meshes](https://modelnet.cs.princeton.edu/ModelNet40.zip) · [same resampled archive](https://huggingface.co/datasets/Pointcept/modelnet40_normal_resampled-compressed/tree/e8c65cbfb3a8f38d291f26144a3c2d0b5b429616) | 40 classes, 9,843 training and 2,468 test objects |
| `objbg` | [ScanObjectNN project](https://hkust-vgd.github.io/scanobjectnn/) · [official HDF5 ZIP](https://hkust-vgd.ust.hk/scanobjectnn/h5_files.zip) | OBJ-BG, main_split, objectdataset |
| `objonly` | [Official variant definitions](https://github.com/hkust-vgd/scanobjectnn) · [same HDF5 ZIP](https://hkust-vgd.ust.hk/scanobjectnn/h5_files.zip) | OBJ-ONLY, main_split_nobg, objectdataset |
| `pb` | [ScanObjectNN data index](https://hkust-vgd.ust.hk/scanobjectnn/) · [same HDF5 ZIP](https://hkust-vgd.ust.hk/scanobjectnn/h5_files.zip) | PB-T50-RS, main_split, objectdataset_augmentedrot_scale75 |
| `part` | [ShapeNetPart HDF5 mirror](https://huggingface.co/datasets/larryshaw0079/ShapeNetPart/tree/005709c8d65118ac332bafcf511a91ff339d57ff) · [nine checksums](part_files.json) | 16 categories, 50 global parts, known category, 2,048 points per object |
| `s3dis` | [Stanford study](https://www.cv-foundation.org/openaccess/content_cvpr_2016/html/Armeni_3D_Semantic_Parsing_CVPR_2016_paper.html) · [indoor HDF5 block archive](https://huggingface.co/datasets/cminst/S3DIS/resolve/13c9e6c1ba5508228fe4329d3adfa1cbbc90f731/indoor3d_sem_seg_hdf5_data.zip) | Area 5, 13 labels, provided 4,096-point blocks, XYZ, RGB and normalized coordinates |

Use a fresh folder named `data7`. The complete download is about 17 GB before unpacking. Reserve at least 45 GB of free disk for data, intermediate files and checkpoints, plus the Python environment. Allow at least 32 GB of host RAM per worker. These are planning estimates. Download on one host and reuse the same prepared folder on both GPU hosts. Run only one writer during preparation.

```bash
python benchmark_data.py --links
python benchmark_data.py --root data7
python benchmark_data.py --root data7 --check-only
```

You can request a subset on both the preparation and training commands, e.g. `--datasets m10 m40`. Interrupted downloads use partial files and HTTP range requests. A second run reuses existing files. The ModelNet10 list is checked against the official contiguous train and test filenames per class. Missing ModelNet10 lists are reconstructed from those exact ranges. Both ModelNet tasks use the same resampled point source. [The official ModelNet10 mesh archive](https://3dvision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip) is only needed for the separate CPU pilot.

If you already have pre-sampled data, use `python prepare.py text10 --source /path/to/modelnet40_normal_resampled --out data7/m10.npz` and the corresponding `text40` command before the automatic step. The script accepts existing classification NPZs with the required names and checks their arrays. For local ScanObjectNN data, place the HDF5 main split directories under `data7/raw/h5_files/`. For local ShapeNetPart put the nine verified HDF5 files under `data7/part/`. For S3DIS put the HDF5 blocks with all_files.txt and room_filelist.txt directly in `data7/s3dis/`.

## 3. Choose one execution plan

First verify the schedule. A dry run does not require the files to be present.

```bash
python new_study.py --data data7 --out runs/new --dry-run
```

For the quickest meaningful accuracy comparison, start with `--datasets m10 --seeds 0` on the A100. Run the full command later in the same root and the completed job will be skipped.

### Both cards in parallel

On a shared host use one terminal per card. Confirm CUDA device order. This example assumes that index 0 is the A100 and 1 is the H100. On separate one-GPU machines use index 0 on both, the same repository revision and identical data. When the scheduler exposes only your assigned GPU, retain its existing visibility settings.

**A100 40 GB, terminal 1**

```bash
source .venv/bin/activate
CUDA_VISIBLE_DEVICES=0 python new_study.py --gpu a100 --data data7 --out runs/new_a100 --seeds 0 --batch 32 --dense-batch 8
```

**H100 80 GB, terminal 2**

```bash
source .venv/bin/activate
CUDA_VISIBLE_DEVICES=1 python new_study.py --gpu h100 --data data7 --out runs/new_h100 --seeds 1 2 --batch 32 --dense-batch 8
```

**After both have finished**, make both output folders available on one machine. Combine new-method results with the following command.

```bash
python scoreboard.py runs/new_a100 runs/new_h100 --out reports/all_seeds
```

### One card only

Pick the appropriate GPU and use just one of these two commands.

```bash
python new_study.py --gpu a100 --data data7 --out runs/new_a100 --seeds 0 1 2
python new_study.py --gpu h100 --data data7 --out runs/new_h100 --seeds 0 1 2
```

The defaults use 300 epochs and FP32. CUDA memory remains to be measured. If a job runs out of memory, use `--batch 16 --dense-batch 4` and fresh roots on both cards. Keep batch settings consistent across the seeds. Use persistent storage and a long-running terminal such as tmux. Resume interrupted jobs by repeating the identical command. Inspect `console.log` in the output root. Report GPU-specific timings separately.

## 4. How to read the comparison

[historical.csv](historical.csv) contains the supplied prior aggregate scores and the prior comparison-table entries. Scores in the comparison table refer to the original protocols. They are not new test observations. The paper appendix separates the previous graph and adaptive-view measurements from the current pilot. The reference for each setting follows.

| Task | Historical score to compare | Metric |
| --- | ---: | --- |
| ModelNet10 | 94.93 | Overall accuracy |
| ModelNet40 | 92.38 | Overall accuracy |
| ScanObjectNN OBJ-BG | 85.89 | Overall accuracy |
| ScanObjectNN OBJ-ONLY | 86.14 | Overall accuracy |
| ScanObjectNN PB-T50-RS | 78.14 | Overall accuracy, with 79.60 for a separate repeated-time ablation |
| ShapeNetPart | 82.01 / 85.10 | Category / instance mIoU |
| S3DIS Area 5 | 48.50 / 82.62 | mIoU / point accuracy from the earlier adaptive-view model |

**new_results.csv** contains individual seed measurements. **historical_gaps.csv** contains the new mean, sample standard deviation, seed IDs, historical score and signed difference in percentage points. Positive values mean the new aggregate exceeds that reference numerically. No paired confidence interval can be inferred against an aggregate historical score. Partial studies show only the completed tasks and seeds. Expect 27 per-seed metric rows for three complete sweeps and 9 for one. The one-card launcher writes these tables under `summary/` after each fit.

The classification endpoint is the `matched` training recipe with `joint` spatial readout. Validation chooses the ridge penalty and gain, including zero. A same-checkpoint uncorrected forward evaluation measures whether spatial correction helps. This is part of the new fit. No weights for the old model are needed. Internal validation on augmented PB rows may share underlying object identities. Keep the official test split isolated. For the dense extension, ShapeNetPart uses the known category and scores all 2,048 points. S3DIS holds out validation rooms outside Area 5, samples 1,024 points per training block, and scores all stored validation/test points in disjoint groups. Overlapping source blocks can duplicate room points. Do not describe the block evaluation as deduplicated room IoU. These protocols differ from the archived runs and the scores alone cannot establish an improvement under identical training conditions.
