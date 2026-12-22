# Gap analysis: our neural-operator work vs the group standard "NO paper minimum requirements V4"

Internal working file, 22 December 2026. The source document arrived with Professor Rabczuk's email of 22 December
(`correspondence/attachments_2026-12-22/NO_paper_minimum_requirements_V4_formatted.docx`). It replaces the
reconstruction in `Practical_Examples/omar_pfem/verification_agent/no_requirements.md` (NR1-NR15).

Status values: **MET**, **PARTIAL**, **MISSING**, **N/A** (with reason). Each assessment is based on the code and
the stored results. Items marked (check) still need confirmation in the result files before they are reported.

## 1. The 14 items of the "minimum bar at a glance"

| # | Requirement (V4) | Status | What we have | What is missing |
|---|---|---|---|---|
| 1 | Problem family: varying vs fixed, ranges, sampling | MET in substance | every class: 4 varying parameters (dimensions, Poisson's ratio, load) with ranges, Latin hypercube sampling with fixed seeds (`dataset_platform.sample`); fixed: material law, plane strain, BC types, element; all in the data manifests | a "varying vs fixed" table per class in the paper/report (text only) |
| 2 | MMS family, solver verified first | MET once MS-R is scored | MS (32 2D families) and MS3 (12 3D families), smooth + steep, exact references; FEM ladder vs exact; code MMS per formulation | final MS-R scores |
| 3 | Data-driven resolution study: independent solves on different meshes; standard and Sobolev | PARTIAL | training sets solved independently at level 8, level 16 and the reference level (`train_L8`, `train_L16`, `train`) on the hand-made classes; L2 and L2+H1 (Sobolev) losses exist | full matrix for both losses (check which losses were run on `train_L*`); mixed-resolution model; every cell against a common reference |
| 4 | Resolution transfer: 2 training x 5 inference resolutions | PARTIAL | inference on 3 meshes (`test_M16`, reference, `test_M64`) | 5 inference resolutions (2 coarser, training, 2 finer); the MMS version against the exact solution |
| 5 | N_theta / N_q / N_u decoupling | MISSING (only required if resolution independence is claimed) | parameter counts recorded per model; KINN integration levels 44/88/132 at fixed network | controlled fixed-N_theta study with increasing N_q and N_u against the exact MMS solution |
| 6 | Learning baselines on the same backbone: data L2, data Sobolev, physics-only, hybrid | PARTIAL | data L2 and data Sobolev (L2+H1) on the same backbones; physics-only only as KINN (different backbone, one instance per training) and as PINO in the paper's 7-case table | physics-only (energy loss) and hybrid (data + energy) on the SAME DeepONet/Transolver backbone and split |
| 7 | Accuracy: L2, H1, energy, global and local QoIs | MET | `no_qoi.py`: L2, H1, energy, reaction force and moment, Cauchy stress, local displacement and von Mises, peak von Mises; mean/median/p95/max | standard deviation and full quantiles in the tables (available in the per-sample rows) |
| 8 | Full computational cost | PARTIAL | data generation CPU time per sample, training wall time, inference, break-even; batch size; parameter count | training time per unique sample in the tables; preprocessing/meshing time separated; peak GPU memory in training and inference; early-stopping metadata (see 12) |
| 9 | Optimised numerical baseline, same hardware, matched accuracy, coarse Pareto points | MET | `fem_fast` cuDSS on the same GPU as the training, batch 1/5/10, levels 2-8, independent check to 1e-6; iterative solvers, Warp, TensorMesh, torch-fem studied; matched accuracy per QoI | - |
| 10 | Optimise both sides | PARTIAL | FEM side extensive (direct vs iterative, cuDSS, reuse of symbolic factorisation, batching, GPU-native codes); NO side: equal tuning budget, several architectures, seeds | NO side: mixed precision, compilation, training batch-size sensitivity at equal optimiser steps |
| 11 | Batching and memory scaling, equal memory budget | PARTIAL | FEM throughput at batch 1/5/10 at several levels | NO batch-1 latency, throughput curve, throughput-optimal and maximum batch, peak memory, at low AND high resolution; equal-GPU-memory comparison |
| 12 | Early stopping: validation only, best checkpoint, audited | MISSING | fixed budget (400 epochs, one-cycle schedule), last checkpoint; validation split used only for tuning | validation-monitored stopping (H1 or composite), best checkpoint, audit by running to the full budget, wall-clock saving |
| 13 | Break-even incl. data generation | MET | break-even per QoI with data generation + training, batch 1 and batched FEM (`no_zoo_breakeven.py`, `round_ng.py`, `gpu_timing_score.py`) | - |
| 14 | ID, interpolation, OOD, resolution transfer separated; V&V record | PARTIAL | test samples are drawn from the same parameter box (interpolation, correctly not called OOD); resolution transfer reported separately; manifests, pre-registrations, scores archived in the repository | a true OOD test (outside the parameter box, other load type or geometry family); public deposit of data and code |

## 2. Further points of the V4 checklist (Sec. 20) not covered above

| V4 point | Status | Note |
|---|---|---|
| Difficulty quantified in physical terms (Sec. 14: strain range, nonlinearity, near-incompressibility) | PARTIAL | peak strain and min J are known per sample in 3D; to be tabulated for all classes |
| At least one worst-case/failure result | MET | worst-case errors, inverted elements of operators near singular corners (NR6 finding), wrong-equilibrium coarse FEM |
| Min/mean/max nodes, elements, integration points; element and quadrature details | PARTIAL | known per level; table to be written |
| Warm starts, matrix-free, mixed precision, multi-GPU considered | PARTIAL | matrix-free/iterative and GPU codes studied; mixed precision (Warp float32) studied; multi-GPU not needed at current sizes (becomes central for the large-scale step) |
| Hybrid NO + solver (Sec. 15: NO-predicted Newton start, NOWS/PFEM style) | PARTIAL | exploratory warm-start study of 5 December (parked); not yet with full cost |
| Cold vs warm FEM cost | PARTIAL | analysis/factorisation/solve separated in gputime; cold vs reused symbolic factorisation to be reported explicitly |
| Language rules (Sec. 18) | MET | "inference speedup" vs end-to-end, no OOD claim for interpolation; to be re-checked in the final text |

## 3. Proposed work to close the gaps (needs Omar's go-ahead; pre-register before running)

1. **Early stopping (item 12)**: validation split from the training data, monitored validation H1 (or L2+H1), best
   checkpoint, patience rule; audit = continue to the full budget and compare; report best/stop epoch and time saved.
   Cheap: re-train the round-NG/round-Z finals.
2. **Resolution transfer matrix (items 3, 4)**: on the MS-R manufactured families (exact reference): train at 2
   levels, evaluate at 5 levels; data-driven version with independent solves at 2 levels + mixed; L2 and Sobolev.
3. **Learning baselines on the same backbone (item 6)**: physics-only (energy loss on the FE mesh, PFEM-style) and
   hybrid (data + energy) for the same DeepONet/Transolver, same split and budget.
4. **Batching and memory (items 10, 11)**: NO inference batch sweep 1 to maximum, training batch sensitivity at
   equal optimiser steps, mixed precision, peak memory, at a low and a high resolution, with the FEM batch data.
5. **OOD (item 14)**: test samples outside the parameter box (load, dimensions) and one unseen class family.
6. **Decoupling (item 5)**: fixed N_theta, increasing N_q and N_u on the MMS families for the physics-informed model
   of point 3.
7. **Text only**: varying/fixed tables, difficulty measures, discretisation table, cold/warm FEM cost, V&V record,
   public data/code release.

Then `no_requirements.py` is rewritten for the V4 items and re-run on all classes.
