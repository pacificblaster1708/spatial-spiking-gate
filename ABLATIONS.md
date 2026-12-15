# Experiment map for one GPU

Use [the seven-setting study](BENCHMARKS.md) to skip historical training. The optional grids below retrain controls.

The single-GPU runner is `run.py`. `launch.py` orchestrates it and adds diagnostics, the matched permutation controls, density adaptation and optional energy readings. The smaller `study.py` and `train.py` entry points remain for the earlier pilot. Use one root per dataset, sampler, point budget and hyperparameter configuration.

## Primary comparisons

1. Train the native backbone. For identical trained weights and ordered test objects, compare `base`, `recurrence` and `factor`. Count label changes in addition to timing. Native materializes edge differences, recurrence projects before gathering but retains the graph neuron, and factor replaces the repeated graph update by a static first-crossing test. The temporal classifier remains recurrent.
2. On the same fixed native weights compare `factor` against `joint`. Inspect paired fixes, harms and gains by class. Compare `joint` against `rate`, `xyz` and `additive`. Every probe includes the same original logits and its gain grid includes zero. A zero gain means the correction was disabled by validation. It can still incur descriptor overhead in the timed implementation.
3. Test `aligned` against `shuffled` from `controls.py`, first for the native spiking features and then for the conventional graph network. Both linear classifiers have 27 × 512 × classes weights. The shuffle is fixed per object and preserves the position and activation marginals. Only the association changes. The continuous network uses the output of each rectified max-pooled feature block. Independent fits allow comparing the role of spatial evidence within each model.
4. Keep the single 1,024-point input, disjoint-group evaluation and multi-seed ensemble results separate. The pilot is exploratory. A main result requires repeated training, per-seed results and a matched data protocol.

## Training schedule

Each arm runs seeds 0, 1 and 2 by default. Common settings are 300 epochs, SGD, momentum 0.9, weight decay 0.00001, cosine LR 0.1 down to 0.001, dropout 0.5, smoothing 0.2, batch 32, k 20 and T 4. Training shuffles point order, scales each axis independently from 2/3 to 1.5 and translates each axis from −0.2 to +0.2. Validation uses fixed point order and a common internal class-stratified split with seed 112. The first epoch that maximizes the number correct wins. Batch normalization stays frozen throughout evaluation.

| ID | Change from the projected recurrent training reference |
| --- | --- |
| native | Dense original graph and temporal readout with full recurrence |
| factor | Projected graph, dynamic feature neighbors, maximum before recurrent spike generation |
| matched | Static first-crossing gate with a centered clipped surrogate during training |
| spatial | Geometry-based secondary key for tied feature distances |
| consistency | Two permutations per example and symmetric temperature-2 consistency with coefficient 0.25. Dropout masks also differ |
| ann | Continuous leaky-ReLU graph with matching widths |
| rt | Rebuild each graph for each step, retain temporal features, shared normalization across time and batch, batch capped at 8 |
| factor_small | Recurrent projected control with the same batch cap as rt |
| t1 | Recurrent T = 1, maximum first |
| t2 | Recurrent T = 2 |
| t6 | Recurrent T = 6 |
| matched_t1 | Matched surrogate at T = 1 |
| matched_t2 | Matched surrogate at T = 2 |
| first | One step, first maximum over binary events |
| uniform | One step, distribute pooling gradient across maximizing bits |
| argmax | One step, select the bit of the largest continuous current |
| fixed_t1 | One step, fixed graph voltage 1 |
| fixed | Four steps, fixed graph voltage 1 |
| fixed125 | Four steps, fixed graph voltage 1.25 |
| fixed150 | Four steps, fixed graph voltage 1.5 |
| leak | Graph leak 0.8 |
| k10 | Ten neighbors including the eligible query |
| k40 | Forty neighbors |
| xyz | Use XYZ distances at every layer |
| partial | Use XYZ distances in stages 1 and 2, then feature distances |
| blocks | Matched surrogate, train on first 128 sites, compare direct 1,024-point transfer and 4 or 8 disjoint groups |

Fixed-voltage and leak changes apply to graph layers. The head always uses its own temporal recurrence in spiking models. The RT control is a shared-BN design with full temporal graph recomputation. The consistency arm doubles the number of views processed in a training step. The XYZ controls recompute distances even where a graph could be cached. Interpret speed accordingly.

## Run only the desired question

```bash
# Define DATA, C and ROOT as in README.md
python run.py --suite all --out "$ROOT" --dry-run
python run.py --data "$DATA" --classes "$C" --out "$ROOT" --suite routing
python run.py --data "$DATA" --classes "$C" --out "$ROOT" --suite time
python run.py --data "$DATA" --classes "$C" --out "$ROOT" --suite threshold
python run.py --data "$DATA" --classes "$C" --out "$ROOT" --suite graph
python run.py --data "$DATA" --classes "$C" --out "$ROOT" --suite controls
python run.py --data "$DATA" --classes "$C" --out "$ROOT" --arms native ann blocks --seeds 0
python controls.py --root "$ROOT" --data "$DATA"
python compare.py "$ROOT"
```

Each command skips jobs with completed reports. `--stop-after 1` stops at a job boundary. If you want a two-epoch plumbing check use a separate root with `--epochs 2 --seeds 0`. Changing total epochs changes the cosine schedule and is deliberately rejected during resume. Use `--fast` only in a separate trial directory. It omits slow boundary methods from the native inference panel.

## Inference and selection

For native weights the main runner evaluates dense computation, projected recurrence, static execution, spatial tie breaking, majority over tied neighborhoods, boundary union, canonical sorting, duplicate-center reuse, certified early stopping and four linear probes. The spiking spatial, consistency, matched, factor and block training arms also fit the four probes. All remaining arms are evaluated using their own graph settings. The fast static graph gate is used at inference for projected models. The dense native and repeated-time arms keep their recurrence.

The fitting split alone is used to center descriptors, solve the ridge problem and rescale the readout. The validation grid compares penalties 0.03, 0.3 and 3, and gains 0, 0.25, 0.5, 1, 2 and 4. Ties prefer smaller gain and then smaller penalty. Each `locked.json` is written before scoring test inputs for that job. The validation choice is per trained checkpoint. It is not a single global winner across training arms. Avoid choosing the highest test row. The reference for `refit` and `transfer` in the grouped arm is `group8`. `direct` applies a small-graph checkpoint to a full graph without retuning its weights. `refresh.py` updates running statistics using fitting objects only.

Use `scores.csv` for within-run comparisons and `paired_ci.csv` for matched comparisons with the dense native model. The first uses 10,000 paired object draws. The second samples seed indices and a common set of object indices with replacement, retaining pairing across models. Three seeds still give uncertain estimates. Treat intervals as descriptive. Report all completed seeds, missing jobs, individual class effects and inference cost. These scripts cover classification. Segmentation, live sensor acquisition and neuromorphic energy are outside the tested scope.

