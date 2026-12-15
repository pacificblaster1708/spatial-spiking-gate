# What has been checked

Local tests ran on Windows, Python 3.12.16, PyTorch 2.8.0+cpu and NumPy 2.3.5. CUDA training, A100 and H100 capacity, speed and energy remain unverified. The main paper reports the included CPU pilot. Appendix F separates historical aggregate scores and planned experiments. Synthetic tests only check software behavior.

| Check | Observed result |
| --- | --- |
| Saved evidence | All pilot checksums and paired-score audits passed, including 833/908 on the exploratory eight-group refit |
| Kernel and gradient checks | Six backward cases, 440 enumerated shell counts, 576 median channels and zero hard-gate mismatches on the four scalar grids |
| Full small suite | All 26 configurations completed a synthetic training epoch, validation and test flow. The summary contained 63 inference rows and 126 timing rows |
| Rerun | All 26 finished jobs were skipped |
| Interruption test | An artificial stop after the epoch-one atomic save yielded exactly identical final and best CPU state tensors after resuming a two-epoch run |
| Matched readouts | Aligned and shuffled descriptors completed on spiking and continuous synthetic models |
| Shape check | Native, factored and matched arms each completed a 1,024-point forward, backward and evaluation step with CPU batch size 2 |
| Input and output | A generated ten-class text fixture passed conversion and two one-epoch native fits. The summary produced eight paired and eight ensemble rows. The single-object joint classifier reproduced the corresponding saved logits within 0.0001 absolute tolerance |
| Scheduling | The default all-suite dry run lists 78 fits and 23,400 epochs. The launcher dry run includes diagnostics and density adaptation |
| Figures | Three signed example maps reconstructed the observed change in true-class margin within 0.001, including the regression. The paper compiled to 14 pages with eight pages of main text |
| New-method study | The dry run produced 15 classification and six segmentation fits without prior-model training. A two-seed fixture passed the historical score comparison. Both segmentation models completed a synthetic epoch, propagated gradients to the first graph layer and completed full point-count inference |
| Data sources | Remote byte ranges verified the resampled ModelNet archive, ScanObjectNN main split filenames, ShapeNetPart HDF5 fields and S3DIS block index. The three ScanObjectNN converters ran on synthetic HDF5 files. Complete downloads and full training remain unverified |

The setup shell script was syntax checked. Provisioning a Linux CUDA environment and measuring NVML require a compatible machine. Use the preflight stage before a long run. The ScanObjectNN and full ModelNet40 protocols are supplied for future experiments. No accuracy claim for these protocols is inferred from software tests.


The updated LaTeX project was compiled from the article, bibliography, style files, seven native PGF/TikZ drawings and their numeric TeX inputs. No external figure PDFs were present. Three signed visual examples were checked against saved scores. The A100 first-run and H100 full-study commands were dry-run tested. A split two-seed CPU fixture passed the report merger, including the per-GPU provenance column.
