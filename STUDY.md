# Where Spikes Occur in Dynamic Graph Networks

For the complete, audited run use [RUN-H100.md](RUN-H100.md). This page describes the individual stages. The `paper.sh all` convenience command uses smaller defaults and excludes the extra review experiments. Its `pack` command creates a basic archive in the same location. Use `h100_all.sh pack` for the full audited archive.

## Start on one H100

Use Linux with a recent NVIDIA driver, one visible GPU and persistent storage. H100 80 GB and H100 NVL share the defaults. An A100 40 GB uses the same FP32 recipe. The training batch affects batch normalization. Keep it fixed across comparisons. The runner respects the scheduler's GPU assignment.

~~~bash
# In the repository directory
bash setup.sh                 # once on a fresh host
bash paper.sh first           # OBJ-BG, seed 0
bash paper.sh pack
~~~

The first command after setup starts a real training run. The first result is the clean classification comparison. It then fits the alignment controls and measures routing. Existing completed `h100_first.sh` directories are reused if their inputs, code and settings match. If a job already owns the same directory, wait for it to finish. Run from the previous checkout or set `--data /path/to/data7 --out /path/to/runs/recovery`. Relative paths are resolved at the repository root.

To check a host before committing to the run, use `bash paper.sh check`. This performs one training update on the requested real data and discards the weights. To start with ModelNet40, use `bash paper.sh first --datasets m40 --seeds 0`. The scan protocol is documented in [RECOVERY.md](RECOVERY.md). Downloads are enabled unless you pass `--offline`. A local ScanObjectNN archive may be passed using `--scan-zip /path/to/h5_files.zip`.

## Experiments in priority order

| Command | Default scope | New training |
| --- | --- | --- |
| `bash paper.sh plan` | Print the default full schedule | None |
| `bash paper.sh first` | OBJ-BG, seed 0, native classification and paired spatial tests | One 300-epoch selection run, then one refit up to the validation-selected epoch |
| `bash paper.sh core` | OBJ-BG, ModelNet40, ModelNet10, OBJ-ONLY, PB-T50-RS, seeds 0/1/2 | Only missing native runs and their refits |
| `bash paper.sh profile` | All five classification settings, seeds 0/1/2 | Reuses finished core checkpoints to time the two-fold policy. Requires the specified runs to be complete |
| `bash paper.sh mechanism` | OBJ-BG and ModelNet40, three seeds | Reuses native runs or completes them first |
| `bash paper.sh stress` | Five classification settings, three seeds | Reuses native runs or completes them first |
| `bash paper.sh sampling` | OBJ-BG, three seeds, five progressively changed settings | Four extra selection fits per seed if the original run is present, validation only |
| `bash paper.sh controls` | OBJ-BG and ModelNet40, three seeds, 27 distinct control recipes | Separate 300-epoch holdout fits. The original selection checkpoint supplies the native comparator |
| `bash paper.sh dense` | ShapeNetPart and S3DIS Area 5, three seeds, six variants | 36 dense fits |
| `bash paper.sh all` | Core, mechanism, stress, sampling, controls, dense and profile in order | Large schedule. Run `plan` first |
| `bash paper.sh report` | Summarize completed stages | None |
| `bash paper.sh pack` | Write reports and a weight-free archive | None |

The stages can be run independently on one GPU. For a quick sequence that produces the main classification evidence first, run the following.

~~~bash
bash paper.sh core --datasets m40 objbg
bash paper.sh profile --datasets m40 objbg
bash paper.sh mechanism --datasets m40 objbg
bash paper.sh stress --datasets m40 objbg
bash paper.sh pack
~~~

Subsets are explicit. `bash paper.sh controls --datasets m40 --seeds 0 --groups routing` runs just the four ordering arms and the matched holdout reference. `bash paper.sh dense --datasets part --dense-arms spatial global shuffle` runs three variants on the part labels. Use `--groups routing dynamics neighborhood compute transfer` for all control families. The `all` command uses the defaults per stage unless `--datasets` or `--seeds` overrides them. Setting all seven datasets explicitly also expands the control arms to every applicable dataset. Independent scan variants are related measurements.

For an exclusive physical GPU with a working NVIDIA energy counter, add `--energy` to `first`, `core`, `stress` or `controls`. The default run skips energy. The meter reads the board's cumulative counter in five rotated repetitions, each lasting at least one second. No idle power is subtracted. Other jobs contaminate this quantity. An unavailable counter yields an explicit status. Inspect `energy.csv` before making an energy claim. For the extra holdout comparison include `--groups compute dynamics` with `controls --energy` and read `control_energy.csv`. The extra instrumentation does not run during the normal timing comparison.

## Which result answers each question?

1. **Does the locked system improve accuracy?** Read `decisions.csv` first. Compare locked versus native in `paired.csv`. The historical scores are context. They do not have paired predictions. OBJ-BG needs at least 500 correct out of 581 to exceed 85.89%. Report changes from the matched native network and from the historical target separately.
2. **Does pairing help?** Compare fixed `joint` against `independent` (product of marginals), the three `shuffle` fits (permutations 271, 577 and 811), `covariance` and `linear`. Each permutation preserves all channels of each code and the positions. It is generated from the object ID and stream, independently of the training seed. Fit the controls on their own training representations. Use the same positive gain 0.5 and ridge 0.3. The archived validation-tuned comparison cannot isolate feature count.
3. **Does the penalty help?** Compare `ordinary` against `regularized`. The first fixes gamma at zero. The second chooses gamma from 0, 0.25, 1 and 4. Both use ridge 0.3 and gains 0, 0.25, 0.5, 1, 2 and 4. Validation ties prefer less regularization, then a smaller gain. Fixed gamma rows hold the gain at 0.5. A chosen gamma or gain of zero is an important outcome. The block penalty excludes cross-channel covariance terms. It fits on training features and folds into the linear weights at inference.
4. **What changes near a decision boundary?** `routing.csv` reports target and actual fractions, fixed and harmed counts, calibration, accuracy, and the exact expected gain of uniformly routing the same number of rows. Set thresholds from the selection model's clean validation margins at 5, 10, 20, 35, 50 and 80 percent. The full refit can shift the realized fraction. Include the endpoints. The 20% fixed-map path is executed with dynamic indexing and checked against its masked equivalent. Other budgets are logit replay. Report fixed and regularized heads independently. The spatial head is the only skipped work. The backbone always runs. Compare `fixed_perp` and `fixed_radial` with the complete update to distinguish ranking changes from confidence rescaling.
5. **Which channels matter?** `mechanism` refits layer-only and leave-one-layer-out descriptors, grids of side 2, 3 and 4, and an equal-width descriptor of pre-spike currents on the same graph. `dynamics.json` logs per-layer membrane trajectories, first-spike times, recurrent versus collapsed bit discrepancies and multiple crossings. The first 32 validation examples are a diagnostic sample.
6. **Does it survive shifts?** `stress` applies the same object-specific draw to every method, seed and severity. The schedule below defines a custom diagnostic on sampled XYZ. It is not a score on an official corruption benchmark. Report clean accuracy, accuracy by severity, change from clean, performance versus native, macro accuracy, NLL, Brier score and 15-bin ECE. Include the order control and mixed cases separately.
7. **Which training choices matter?** `routing` compares max of currents, first maximizing bit, uniform derivative over equal bits and the continuous-argmax route at T=1. `dynamics` covers T=1/2/4/6, matched static training, three constant thresholds and leak. The `aligned1` control uses the one-step classifier with a graph cutoff and surrogate identical to the four-step `matched` graph. Compare it with `matched_t1` to isolate the cutoff, and `matched` to isolate the duration of the readout. `fixed_t1` uses the one-step recurrent graph with a constant threshold. `neighborhood` covers k=10/20/40, coordinate-only, partially static (second layer), and spatial tie breaking. `compute` includes an analog graph, repeated-time graph, and a static counterpart matched to the repeated-time batch size. `transfer` tests the four routing rules on a pointwise MLP with global max pooling. This is a controlled architecture test, not a published PointNet result.
8. **What about segmentation?** `spatial` interpolates a 27-cell local estimate to the points. `global` replaces that estimate with a repeated global mean of the same width. `shuffle` shifts code rows relative to the grid after a random point permutation. `time1` changes the window to one step. `rate4` uses four-step mean spike counts between graphs. `unrolled4` recomputes a graph per step and passes the mean maps to the decoder. The last two use the same recurrent equations. Report ShapeNetPart class and instance mIoU and S3DIS Area 5 block mIoU and OA. S3DIS is evaluated on all stored block points. Overlapping blocks do not constitute a unique-room evaluation.

## Label-free routing audit

A separate replay asks how often a cheap top-1 prediction agrees with the full readout. On calibration rows, collect the largest base margin among seeds whose labels change, using zero when all agree. Keep the largest of these scores. At inference evaluate the spatial readout if the base margin is at or below this cutoff. A model whose correction was disabled already needs no call. This policy preserves a top-1 decision with a marginal rank guarantee on a fresh exchangeable row, averaged over calibration draws. It need not preserve probabilities, energy, latency or accuracy on a particular dataset. It cannot guarantee safety under a distribution shift.

`replay_exact.csv` averages over every calibration subset of a given size without drawing them. The evaluation row is excluded from its calibration subset. Expected counts are scaled to the total number of saved rows. `replay_crossfit.csv` compares two-way splits starting with random key 2719. The other 49 keys measure sensitivity. The comparison policies route low margin, low maximum probability, or high entropy at a nominal 20%. The historical archive analysis also computes a separate supervised temperature fit on each opposite half. These are retrospective diagnostics only. No replay policy or temperature fit contributes to clean classification scores or hyperparameter selection. For deployment, call `evidence.calibration.threshold` on paired frozen logits from a fresh calibration sample. A threshold for one model uses two arrays of shape (objects, classes). To protect any of several models on the same object, stack their aligned arrays on axis 0. This differs from the validation-budget timing path, which can be profiled directly without taking a calibration subset from the benchmark test set.

The `replay_controls.csv` table uses an identical rank rule with five base confidence measures. The raw logit gap and its normalization by the norm of class-centered logits can be compared with the top-two probability gap, the largest softmax probability and one minus normalized entropy. Keep all comparisons visible.

## Time the calibrated rule

After `core`, run `bash paper.sh profile --datasets m40 objbg` on the same GPU host. For a single completed run use `bash paper.sh profile --datasets objbg --seeds 0`. The model group is explicit because taking a maximum across three models gives different thresholds from a single model. No new training is launched. Both held-out halves execute real indexing on the fixed positive-gain map and the regularized map, alongside unconditional and base calls. Add `--energy` on an exclusive GPU to measure the board counter. Run `bash paper.sh pack` afterwards.

Check `profile_decisions.csv` before reading `profile_timing.csv`. A false verification flag means full, base or routed classes differed from stored replay, or compact inference differed from a masked update. Inspect these rows before interpreting speed. The report distinguishes differences from the full method, which are possible by design, from execution mismatches. Mean latency includes rare expensive calls. A median alone may hide them. Per-batch observations are in the packed JSONs. `profile_energy.csv` identifies unavailable counters and skipped runs. Neither calibration nor timing changes training decisions. Both halves are used for retrospective analysis and must be labeled as such.

## Fixed perturbations

| Intervention | S1 through S5 |
| --- | --- |
| Gaussian jitter, standard deviation divided by maximum centered radius | .005, .01, .02, .04, .08 |
| Replace points by uniform outliers in a centered cube of half-side equal to the radius | 1%, 3%, 5%, 10%, 20% |
| Remove random points and refill from the survivors with replacement | 5%, 10%, 20%, 30%, 40% |
| Remove points nearest to a random anchor, then refill | 5%, 10%, 20%, 30%, 40% |
| Rotation about a uniformly random axis | 5, 10, 20, 40, 60 degrees |
| Volume-preserving stretch, randomly assigned factors (1+s, 1/(1+s), 1) | .04, .08, .16, .24, .32 |

There are 34 conditions per model including clean, one pure index permutation, and both orders of severity-3 jitter and occlusion. The six families are synthetic stresses. A transformation can change task semantics, especially at high severity. Nothing is tuned on these cells. Each completed cell is resumable.

## Reporting and storage

`runs/recovery` contains the training state. `runs/evidence` contains the frozen-head probes, fitted maps, controls and scores. If paths change, use the same `--evidence` value for reporting and packing. Use a new output root for changed settings. The default native protocol uses validation selection then full-data refit. `--protocol holdout` omits refitting. The supervised control arms always use holdout training and include their own native reference, including when launched from a full run. Read the stage column in summary tables.

`reports/paper/ssg-evidence.zip` contains tables and numeric records. It excludes raw clouds, optimizer state, and checkpoints. The paper can use `native-results.tex` after all three 300-epoch GPU seeds of a setting are present. The file reports the native and fast paths, the original validation choice, and the ordinary and penalized maps separately. Partial results remain in CSV. Never select the best test row. `paired.csv` uses 10,000 paired row bootstrap draws, grouping model seeds on each object. The intervals condition on the fitted networks. Related augmented PB rows limit the interpretation of object-level intervals. Standard deviations refer to training seeds. Auxiliary contrasts are descriptive and unadjusted.

Run `python -m unittest -v test_recovery evidence.test_suite` in the activated environment for synthetic checks. To reproduce the archived classification analysis given the original measurements, run `python -m evidence.archive /path/to/ssg_details.tgz --out reports/archive`. No historical model is retrained.
