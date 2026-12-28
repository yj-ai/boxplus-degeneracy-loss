# A Boxplus Degeneracy Loss for Neural Decoding of Quantum Codes

Code, trained decoders and raw results of the paper

> Y. Na and H. Park, "A Boxplus Degeneracy Loss for Neural Decoding of Quantum Codes."

Degeneracy-aware losses for neural decoders of quantum error-correcting codes usually relax the parity constraints of
the stabilizers and logical operators with a differentiable sine surrogate. The boxplus degeneracy loss replaces the
surrogate by a parity-likelihood loss that is exact under the factorized posterior and is computed with the boxplus
operation and binary cross-entropy. The two losses are compared in two public decoders under code-capacity
depolarizing noise:

| Decoder | Codes | Folder |
|---|---|---|
| Astra, graph neural network decoder [1] | bivariate bicycle [[144,12,12]], rotated surface [[49,1,7]] | `astra/` |
| NBP4 and NOBP4, neural belief propagation [2] | toric [[200,2,10]], generalized bicycle [[126,28,8]] | `nbp4/` |

Both folders are built on the public code of the decoders. The original files that are needed are included
unmodified; the loss and the training and evaluation scripts are added next to them (see "Original code and licenses").

## Contents

```
astra/
  deg_loss.py                          the degeneracy term (boxplus, sine, none) and the two row sets (dense, sparse)
  bb_panq_deg.py                       training on bivariate bicycle codes
  bb_test_deg.py, bb_test_pair.py      evaluation; evaluation with the outcome of every test block stored
  gnn_train_surf.py, gnn_test_surf.py  training and evaluation on the rotated surface code
  grad_stats_deg.py, rowgrad_core.py   row-gradient statistics recorded during training
  run_*.sh                             one script per experiment
  tests/                               CPU checks
nbp4/
  deg_loss_nbp4.py                     the boxplus loss for NBP4
  nbp_deg.py, nbp_orig.py              decoder class with a selectable loss; loader of the original classes
  train_toric_deg.py                   training of NBP4 and NOBP4 on the toric code
  train_toric_deg_basis.py             the same with a second generating set of the normalizer (basis_HL/)
  train_code_deg.py                    training on the generalized bicycle code
  train_toric_deg_vecsine.py           sine loss vectorized over the batch (timing comparison only)
  grad_stats_nbp4.py, rowgrad_core.py  row-gradient statistics recorded during training
  nobp4_shift_test.py                  untrained decoder with a constant added to its weights
  simulateFER_deg.cpp, build_sim.sh    FER simulator that also counts flagged and unflagged failures
  eval_fer_deg.sh, eval_fer_code.sh    evaluation of a trained decoder with the simulator
  run_*.sh                             one script per experiment
  tests/                               CPU checks
analysis/                              scripts that produce the tables and figures from the raw outputs
requirements.txt, requirements-full.txt
```

## Requirements

The experiments were run with Ubuntu 20.04, Python 3.11, PyTorch 2.5.1 (CUDA 12.1), NumPy 1.26, SciPy 1.11 and
g++ 9.4 (for the FER simulator of NBP4). Every run uses one NVIDIA GeForce RTX 4090 (24 GB).

```
pip install -r requirements.txt
```

`requirements.txt` lists the packages that the code imports; `requirements-full.txt` is the complete package list of
the environment. The shell scripts are started with `bash` from the folder that contains them, in a shell in which
`python` is the interpreter of this environment. `<gpu>` is the index of the GPU. `DRY=1` in front of a `run_*.sh`
script other than `run_arm.sh` prints the commands of the script without running them.

## Trained decoders and raw outputs

The weights of all decoders and the raw outputs are attached to the release of this repository (Releases page) as
archives. Unpack them in the repository root; they add folders below `astra/` and `nbp4/`.

| Archive | Content |
|---|---|
| `astra_weights.zip` | weights of the [[144,12,12]] decoders: the checkpoint with the lowest validation LER of every run (`*_best.pth`) and four snapshots of the boxplus gradient-logging runs |
| `astra_outputs.zip` | training logs, evaluation outputs for every rate, block outcomes of the paired evaluation, timing logs, the sparse row set |
| `astra_grad.zip` | gradient records written during training (320 MB unpacked) |
| `surface.zip` | weights, training logs and evaluation outputs of the surface-code decoders |
| `nbp4_outputs.zip` | training logs, simulator outputs for every rate, gradient records, timing logs |
| `nbp4_weights.zip` | weights of the NBP4 and NOBP4 decoders (530 MB unpacked) |

Where the files are:

| Folder | Content |
|---|---|
| `astra/trained_models_deg_shuff/` | [[144,12,12]] runs `BB_n144_k12_d12_<arm>_seed<S>_it30_p0.18_n20000` with the arms `boxplus_dense`, `sine_dense_astra`, `boxplus_sparse`, `sine_sparse_astra` and `noDeg` (no degeneracy term): `_best.pth`, `_log.json`, and `_grad.jsonl` for the sparse arms |
| `astra/trained_models_deg_gradlog/` | gradient-logging runs of the two dense arms (300 epochs) |
| `astra/results_deg/` | evaluation with 1e5 blocks per rate: rates of total, flagged and unflagged failures |
| `astra/results_deg_lowp/`, `astra/results_pair/` | extended evaluation at p = 0.04 and 0.05; paired evaluation |
| `astra/trained_models_surface/`, `astra/results_surface/` | surface-code runs and their evaluation |
| `astra/trained_models_deg_timing/`, `nbp4/training_results/timing/` | timing runs |
| `astra/cache/` | logical representatives of the sparse row set (`deg_loss.py` loads this file and builds it when it is missing) |
| `nbp4/training_results/deg/` | toric-code runs, one folder per run with `log.json`, the weights and the simulator output `simdir/fer_*.txt` (columns: rate, FER, flagged rate, unflagged rate, frame errors, flagged, unflagged, decoded blocks) |
| `nbp4/training_results/deg_gradlog/`, `nbp4/training_results/deg_gradlog_nobp4/` | gradient-logging runs of NBP4 and NOBP4; decoders of the constant-shift check |
| `nbp4/training_results/deg_gb/` | generalized bicycle runs |

Toric-code run folders: `nbp4_L10_m198_it25_<loss>_seed<S>` (NBP4, loss scale 1), `..._<loss>_rows<H or L>_seed<S>`
(row-set ablation), `..._<loss>_basisHL_seed<S>` (second generating set), `nbp4_L10_boxplus_<s0.1, scaled or s3>_seed<S>`
(loss scales 0.1, 0.38 and 3) and `nobp4_L10_m600_it18_<loss>_seed<S>` (NOBP4).

## Experiments

Every experiment is one command. The header of each script describes its arguments, settings and output files.

Astra on the [[144,12,12]] code, run from `astra/`:

| Experiment | Command |
|---|---|
| Sine against boxplus, dense row set | `bash run_arm.sh <gpu> boxplus dense <seed>` and `bash run_arm.sh <gpu> sine dense <seed>` |
| Second (sparse) row set | `bash run_astra.sh <gpu> rows:sparse:<seed>` (boxplus) and `bash run_sine_sparse.sh <gpu> 0 1 2` (sine) |
| Control without a degeneracy term | `bash run_astra.sh <gpu> rows:none:<seed>` |
| Row gradients recorded during training | `bash run_astra.sh <gpu> grad:boxplus:<seed>` and `bash run_astra.sh <gpu> grad:sine:<seed>` |
| Extended evaluation at p = 0.04 and 0.05 | `bash run_eval_lowp.sh <gpu> "sine_dense_astra boxplus_dense sine_sparse_astra boxplus_sparse"` |
| Paired evaluation on common test blocks | `bash run_pair_eval.sh <gpu>` |
| Evaluation of one decoder | `python bb_test_deg.py --d 12 --model trained_models_deg_shuff/<run>_best.pth` |

Astra on the rotated surface code [[49,1,7]], run from `astra/`:

| Experiment | Command |
|---|---|
| Training, both losses | `bash run_surface.sh <gpu> 7 "sine boxplus" "0 1 2"` |
| Evaluation of all trained decoders on common test blocks | `STAGE=eval bash run_surface.sh <gpu> 7` |

NBP4 and NOBP4 on the toric code [[200,2,10]], run from `nbp4/`:

| Experiment | Command |
|---|---|
| Sine against boxplus (NBP4, loss scale 1) | `bash run_scale_sweep.sh <gpu> boxplus "1" "0 1 2"` and `bash run_scale_sweep.sh <gpu> sine "1" "0 1 2"` |
| Loss-scale sweep of the boxplus loss | `bash run_scale_sweep.sh <gpu> boxplus "0.1 0.38 3" "0 1 2"` |
| Row-set ablation (stabilizer rows, logical rows) | `bash run_nbp4.sh rows <gpu> boxplus "H L" "0 1 2"` and `bash run_nbp4.sh rows <gpu> sine "H L" "0 1 2"` |
| Second generating set of the normalizer | `bash run_nbp4_basis.sh <gpu> "boxplus sine" "0 1 2"` |
| Row gradients recorded during training | `bash run_nbp4.sh grad <gpu> "boxplus sine" "0 1 2"` |
| NOBP4, both losses | `bash run_nobp4_seeds.sh <gpu>` |
| NOBP4, row gradients recorded during training | `bash run_nobp4_grad.sh <gpu>` |
| Untrained decoders with a constant shift of the weights (CPU) | `bash run_shift_check.sh all` |
| Evaluation of one decoder | `bash eval_fer_deg.sh <run folder> <iterations> <eps0> -e 300 -r 0.13 0.01 0.02` (NBP4: 25 iterations, eps0 0.1; NOBP4: 18 iterations, eps0 0.45) |

NBP4 on the generalized bicycle code [[126,28,8]], run from `nbp4/`:

| Experiment | Command |
|---|---|
| Training and evaluation, both losses, and the untrained decoder | `bash run_gb.sh <gpu>` |

Training time of both decoders, run from `astra/` on a GPU with no other job:

| Experiment | Command |
|---|---|
| Timing runs | `bash run_timing.sh <gpu> all` |

`run_scale_sweep.sh`, `run_nbp4.sh rows`, `run_nbp4_basis.sh`, `run_nobp4_seeds.sh` and `run_gb.sh` train and then
evaluate each decoder with the simulator until 300 frame errors are collected at every rate (`-e 300`; at most 4.5e7
blocks per rate): at 0.13, 0.12, ..., 0.02 on the toric code (`-r 0.13 0.01 0.02`) and at 0.10, ..., 0.02 on the
generalized bicycle code. The simulator is built by `build_sim.sh` when it is first needed. The second generating set
in `nbp4/basis_HL/` (two `.npy` files and the check record `toric_200_2_HL_check.txt`) is produced by
`python basis_HL/make_basis_HL.py`.

The run scripts write into the folders of the released files and treat the files that are already there as their own
earlier output: finished parts are skipped, unfinished parts are continued or overwritten. To repeat an experiment from
the beginning, run it in a copy of the repository without the archives. To evaluate released weights again and keep
the released outputs, give another output folder: `--out_dir` of `bb_test_deg.py`, `ROOT=<folder>` in front of
`run_eval_lowp.sh` and `run_pair_eval.sh`, `RESROOT=<folder>` in front of `run_surface.sh`. `eval_fer_deg.sh` and
`eval_fer_code.sh` write `<run folder>/simdir/fer_it<iterations>_ep0<eps0>.txt` and replace a released file of that
name; copy the run folder first to keep it.

## Seeds and error sampling

All decoders are trained with the training seeds 0, 1 and 2. A training seed fixes the initialization and the sequence
of training errors, so both losses are trained on the same errors. The seed of a run is stored with its other arguments
in its log (`args` in the logs of `astra/`, `meta.args` in the logs of `nbp4/`).

| Program | Error sampling |
|---|---|
| `astra/bb_panq_deg.py` | `--seed` seeds PyTorch and NumPy; the errors are drawn by the sampling function of Astra (`generate_syndrome_error_volume` in `bb_panq_functions.py`) |
| `astra/bb_test_deg.py` | not seeded by default, as in Astra, so the test blocks of every evaluation are drawn independently; with `--seed` all decoders are evaluated on the same blocks |
| `astra/run_eval_lowp.sh`, `astra/run_pair_eval.sh` | chunk c = 1, 2, ... of rate p uses the sample seed `round(p * 1e4) * 1000 + c` for every decoder |
| `astra/gnn_train_surf.py` | the training set of epoch e is drawn from `default_rng([seed, e])`, the validation set from `--test_seed` |
| `astra/gnn_test_surf.py` | chunk c = 0, 1, ... of rate p is drawn from `default_rng(round(p * 1e4) * 1000 + c)` for every decoder |
| trainers in `nbp4/` | `--seed` seeds PyTorch; the training errors are drawn from `default_rng(seed)` with the rule of the original code |
| `nbp4/simulateFER_deg.cpp` | seeded from `std::random_device`, as the original simulator, so the test blocks of every evaluation are drawn independently |

The sample seed of every chunk is stored in its output file. Repeating a training of NBP4 with the same seed gave
identical weights on our system. Training of Astra on a GPU is not bit-reproducible: two runs with the same seed see
the same errors but do not end with identical weights. The tables and figures are computed from the released weights
and outputs.

## Tables and figures

With all archives unpacked, the following commands, started in the repository root, print the numbers of the tables
and write the figures. They run on the CPU.

```
mkdir -p analysis/out/byw_json

cd astra
python ../analysis/lowp_pool.py --allp > ../analysis/out/astra_pool.txt
python ../analysis/flag_split.py
python ../analysis/pair_eval_an.py
python ../analysis/surface_pool.py --d 7
python ../analysis/timing.py
python ../analysis/phi_sens.py --nbp4 ../nbp4 --threads 4
python ../analysis/phi_sens.py --skip_a --astra --astra_blocks 256 --threads 4

cd ../nbp4
python ../analysis/nbp_grad_an.py
python ../analysis/nobp4_pool.py
python ../analysis/nobp4_cond.py training_results/deg_gradlog_nobp4/nobp4_L10_m600_it18_{boxplus,sine}_seed{0,1,2}
python ../analysis/nobp4_shift_pool.py
python ../analysis/gb_pool.py

cd ..
python analysis/astra_tables.py > analysis/out/astra_tables.txt
python analysis/tab_results.py
python analysis/extra_stats.py analysis/out/astra_pool.txt
python analysis/nbp4_main.py
python analysis/nbp4_controls.py
python analysis/curves.py
python analysis/ts_cos_lam.py
python analysis/ts_pool_bins.py
python analysis/byw.py box_dense,box_sparse 0 299 analysis/out/byw_json
python analysis/byw.py box_sparse 0 999 analysis/out/byw_json
python analysis/byw_groups.py
python analysis/series_data.py
python analysis/fig_grad.py analysis/out/fig_grad.pdf
python analysis/fig_results.py analysis/out/fig_results.pdf
python analysis/fig_series.py analysis/out/fig_series.pdf
```

| Table or figure | Scripts |
|---|---|
| Table 2, numerical precision of the boxplus gradient | `phi_sens.py` |
| Table 3, controls for the degeneracy term | `lowp_pool.py`, `astra_tables.py`, `nbp4_controls.py` |
| Table 4, row gradients during training | `ts_pool_bins.py` (Astra), `nbp_grad_an.py` (NBP4) |
| Table 5, two generating sets of the normalizer | `astra_tables.py` (Astra), `nbp4_controls.py` (NBP4) |
| Table 7, loss-scale sweep | `nbp4_controls.py` |
| Table 8, LER comparison between the two losses | `lowp_pool.py`, `astra_tables.py`, `nbp4_main.py`, `tab_results.py` (table body in LaTeX) |
| Table 9, training time | `timing.py` |
| Table 10, rotated surface code | `surface_pool.py` |
| Table 11, flagged and unflagged failures | `flag_split.py` |
| Table 12, the three conditions | `flag_split.py`, `nbp4_controls.py`, `ts_cos_lam.py`, `nbp_grad_an.py`, `nobp4_pool.py`, `nobp4_cond.py` |
| Fig. 1, gradients of the two row functions | `byw.py`, `byw_groups.py`, `fig_grad.py` |
| Fig. 2, validation LER during training | `fig_results.py` |
| Fig. 3, measurements during the training of Astra | `series_data.py`, `fig_series.py` |
| Numbers in the text | `nobp4_pool.py`, `nobp4_shift_pool.py`, `gb_pool.py`, `pair_eval_an.py`, `extra_stats.py`, `curves.py` |

`stats_util.py` holds the routines shared by the table scripts (reader of the simulator outputs, ratio intervals, number format).

## Tests

The tests check the loss functions, the gradient statistics and the equivalence of the sine arm with one training step
of the original Astra loop. They run on the CPU.

```
cd astra
python tests/test_deg_loss.py
python tests/test_deg_loss_surface.py
python tests/test_rowgrad_core.py
python tests/test_step_equivalence.py
cd ../nbp4
CUDA_VISIBLE_DEVICES="" python tests/test_deg_nbp4.py
```

## Original code and licenses

The two folders are built on the public repositories of the decoders.

Astra [1]: https://github.com/arshpreetmaan/astra (commit `aef60437f4a438b2496f9703e773151721d0bada`), Apache License 2.0
(`astra/LICENSE`).

- Included without changes: `codes_q.py`, `utils.py`, `panq_functions.py`, `bb_panq_functions.py`.
- Derived from files of that repository: `bb_panq_deg.py` (training loop of `bb_panq.py`), `bb_test_deg.py` (evaluation
  of `bb_test.py`), `gnn_train_surf.py` (`gnn_train.py`) and `gnn_test_surf.py` (`gnn_test.py`). The header of each file
  describes its relation to the original file.

NBP4 [2]: https://github.com/kit-cel/Quantum-Neural-BP4-demo (commit `801ccc34a92f013422a90a421e6ad4e2149db86e`), MIT
License (`nbp4/LICENSE.md`).

- Included without changes: `train_toric_L8.py`, `stabilizerCodes.cpp`, `stabilizerCodes.h`, `fileReader.cpp`,
  `fileReader.h`, `helpers.cpp`, `helpers.h` and the parity-check matrices in `PCMs/`.
- Derived from files of that repository: `simulateFER_deg.cpp` (decoding and evaluation of `simulateFER.cpp`). The
  trainers use the decoder class of `train_toric_L8.py`, loaded through `nbp_orig.py`.

All other files were written for this work. The files added in `astra/` are released under the Apache License 2.0, and
the files added in `nbp4/` and `analysis/` under the MIT License.

## References

[1] A. S. Maan and A. Paler, "Machine learning message-passing for the scalable decoding of QLDPC codes," npj Quantum
Information, vol. 11, 2025. https://doi.org/10.1038/s41534-025-01033-w

[2] S. Miao, A. Schnerring, H. Li, and L. Schmalen, "Quaternary neural belief propagation decoding of quantum LDPC codes
with overcomplete check matrices," IEEE Access, vol. 13, pp. 25637-25649, 2025. https://doi.org/10.1109/ACCESS.2025.3539475
