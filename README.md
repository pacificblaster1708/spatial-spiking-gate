# Spatial Spiking Gate (SSG)

Can a point-cloud classifier use **where spikes occur** to improve accuracy while reducing inference cost? SSG records spike activity in 27 spatial bins. The experiment compares spatial and firing-rate readouts on the same trained graph network.

## Where Spikes Occur in Dynamic Graph Networks

See the [paper experiments](STUDY.md) for the full schedule, including matched controls, segmentation, routing, shifts and reporting. The paper runner shares the training directories of the single-run script below. You only need to start one of them.

~~~bash
bash setup.sh                # once, on a fresh GPU host
bash paper.sh first          # OBJ-BG, seed 0, then spatial and routing checks
bash paper.sh core --datasets m40 objbg
bash paper.sh pack           # reports/paper/ssg-evidence.zip
~~~

Use `bash paper.sh plan` to inspect the complete schedule before allocating GPU time. A successful seed-0 run verifies the pipeline. Three seeds are required for the paper tables.

## Single training run without the extra probes

From the repository root, run `bash setup.sh` once on a fresh Linux GPU host. If the Python environment is already set up, start here.

```bash
bash h100_first.sh
```

The default experiment runs **ScanObjectNN OBJ-BG, seed 0**. It verifies the raw scans, samples 1,024 points per object and checks one training update. It then trains for 300 epochs, selects the checkpoint and readout on validation data, and refits on all 2,309 training objects up to the selected epoch. The 581 test objects are reserved for final evaluation.

Run the same command to resume. Use `python report_recovery.py` to check progress.

## Read the results

The default run saves its outputs in `runs/recovery/objbg-native-fps-shuffled-s0/full/`.

| File | What to inspect |
| --- | --- |
| `report.json` | Test accuracy, class averages, changed predictions and the selected readout |
| `cost.json` | Counted operations, measured latency, throughput and memory |
| `details.tgz` | Shareable results and experiment settings without model weights or raw scans |
| `bundle.pt` | Trained model and selected readout for inference |

The [historical scores](historical.csv) are reference values. The OBJ-BG target is **85.89%**. Exceeding it requires at least 500 correct predictions out of 581. The repository contains the experiment code. A completed run supplies the accuracy and GPU timings.

See the [training and evaluation protocol](RECOVERY.md) for dataset preparation, validation rules, ablations, additional seeds and Slurm commands.
