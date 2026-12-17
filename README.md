# Where Spikes Occur in Dynamic Graph Networks

The spatial readout counts active channels at 27 grid vertices. The experiment compares these counts with separate histograms of position and channel activity on the same point clouds and frozen graph features.

## H100 run

Use persistent storage on a Linux GPU host. One visible H100 80 GB or H100 NVL is enough to run the jobs sequentially. See [RUN-H100.md](RUN-H100.md) for data, coverage, recovery and the evidence checklist.

~~~bash
bash h100_all.sh plan
bash h100_all.sh full --energy
~~~

For several matching H100s on **one host**, run this once instead of the single-GPU command. Set N to your allocation.

~~~bash
N=4
bash h100_all.sh full --gpus "$N" --energy
~~~

The launcher assigns independent experiments to free GPUs, keeps per-fit batches fixed and produces one combined results ZIP. It respects `CUDA_VISIBLE_DEVICES`. Use `bash h100_all.sh resume --gpus "$N" --energy` after stopping an earlier full run. Only one launcher should write the same study.

The full command starts the **entire** study, including setup on a fresh host. Only use `--energy` with exclusive physical GPUs. Omit it on a shared allocation. This is a large run with 582 training jobs at 300 epochs plus 15 validation-locked refits. The serial run starts with OBJ-BG seed 0. No pretrained model is required. Stop and relaunch with identical options to resume. A completed matching run from `h100_first.sh` is reusable. Do not start two writers on the same directories.

To inspect the first result before committing to the large run, use `bash h100_all.sh first --energy`. For all classification tests on those native backbones use `bash h100_all.sh main --energy`. Both are included in the full schedule. The optional command `bash h100_all.sh check` verifies data and the training update before committing to full training.

~~~bash
bash h100_all.sh status
bash h100_all.sh pack
~~~

Return `reports/paper/ssg-evidence.zip`. The full run already creates it. `pack` rechecks and exports finished rows when you stop early. `bash h100_all.sh audit` returns a nonzero exit status if any required evidence is missing or invalid. Preserve `data7/` and `runs/` separately for resumption.

The [stage guide](STUDY.md) documents the narrower `paper.sh` interface for individual experiments. The [training protocol](RECOVERY.md) explains input sampling, splits, refitting and Slurm.

## Read the results

- `reports/paper/ssg-evidence.zip` contains numeric results and reports after `pack`. Training weights and raw scans stay on the host.
- `reports/paper/decisions.csv` compares the validation choice with [historical targets](historical.csv). OBJ-BG requires 500 correct labels out of 581 to exceed 85.89%.
- `reports/paper/paired.csv` compares predictions on the same inputs. The uncertainty intervals resample test rows with all model seeds kept together.
- `runs/recovery/objbg-native-fps-shuffled-s0/full/bundle.pt` holds the first fitted model. Use persistent storage for all checkpoints.

The archived analysis and native training are separate experiments. The reported hardware measurements cover the archived paths. A new training run must supply its own accuracy, latency and energy measurements.

## Sources and license

The architecture uses dynamic graph convolutions from [Wang et al.](https://doi.org/10.1145/3326362), the efficient linear reordering in [Li et al.](https://openaccess.thecvf.com/content/ICCV2021/html/Li_Towards_Efficient_Graph_Convolutional_Networks_for_Point_Cloud_Handling_ICCV_2021_paper.html), and a membrane rectifier related to [Guo et al.](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136710036.pdf). The [agreement argument](https://doi.org/10.1561/2200000101) uses a conformal rank calculation. The software is distributed under the [Apache License 2.0](LICENSE). Dataset providers retain their own terms.
