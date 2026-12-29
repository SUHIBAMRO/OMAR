# Round LS: large-scale study (millions of unknowns), plan (30 Dec 2026)

Omar chose the FULL version (finite elements AND neural operators at millions of unknowns), 30 Dec, after being told
it takes weeks and is not guaranteed. Nothing below has run yet. Every prediction is frozen before its data exist.

## Why the platform problems are small
Reference levels of the hand-made classes have 4,616 to 13,566 unknowns (gpu_timing_score.json, T4), and the
generated classes at most ~36,000 (17,979 nodes, the largest NB test mesh). "Millions" is 100 to 1,000 times that.
Over-refining a small class would be artificial: the coarse levels already meet the targets there. The study needs
classes that NEED millions of unknowns.

## Design choice (Omar decides)
A. 2D classes with many features: plates with many holes (grid or random, e.g. 10x10 to 30x30 holes), the
   grammar's existing hole primitives, graded at every corner. 1-4 million unknowns arise from resolving all
   features. Direct solver (cuDSS) is usable in 2D at this size (fill ~ N log N); the n/2n verification needs 4x
   the unknowns, which may exceed one GPU -> iterative fallback for the check only.
B. 3D bodies (tet10, fem_fast3d): millions of unknowns arise naturally, and the paper's stated limitation (3D
   references only 0.4-2.8 % in H1) would be removed. Risk: 3D direct factorisation memory grows ~ N^(4/3); the
   2n check (8x unknowns) needs an iterative solver for 3D hyperelasticity, which this project has not built.
Recommendation: A first (lower risk, reuses the verified 2D pipeline), B as a later step.

## Phases (estimates; the measured basis is stated)
0. Local, this container (no GPU, 4 CPUs, 15 GB): 1-2 days
   - class definitions; mesh generation at 1e5-1e6 nodes (install gmsh locally; cluster jobs that import gmsh
     exclude makalu95);
   - CPU scaling of fem_fast up to the RAM limit -> exponents for time and memory;
   - scalable operators: training on a random subset of ELEMENTS per sample per step (unbiased Monte Carlo
     estimate of the quadrature L2/H1 loss), inference on the full mesh in chunks (Transolver slice tokens are
     sums over points, so they can be accumulated chunk by chunk; cf. Transolver++, million-scale geometries);
     DeepONet is mesh-agnostic already;
   - checkpoint + requeue so that one model can train longer than the 24 h wall limit (chained jobs, resumable);
   - end-to-end test of the exact job path on a small mesh, stub dry run of the bsub lines.
1. Cluster pilot: 1 day. FEM only: largest unknowns per GPU (A100 40/80 GB, H100), time and memory per solve,
   the n/2n verification, nvidia-smi log. Measured basis so far: the old matrix-free Q4 solver needed 7,205 s at
   982,802 unknowns and 27,257 s at 3,925,602 (paper/main.tex, tab:high-dof-q4); the optimised P2 solver was never
   run above ~14,000 unknowns.
2. Data generation: 2-5 days, set by phase 1 (number of training samples pre-registered after the pilot, before
   any training data exist; e.g. 100-250 per class, 25 test).
3. Training: 3-7 days. Basis: Transolver-FiLM, 1,000 samples, 400 epochs took 5.6 h at 17,979 nodes (NB);
   linear growth would give 160-600 h at 30-110 times the nodes -> fewer epochs, element subsampling, chained jobs.
4. Score, figures (round_figures ls: meshes, deformed shapes, von Mises, error maps, inverted elements; time,
   speed-up, memory against unknowns; GPU utilisation; training curves), paper and report: 2 days.
Total about 2-3 weeks of work if the pilot does not force a redesign.

## Questions answered only by the pilot (risks)
- Largest 2D P2 system cuDSS factorises on 40/80 GB; time per Newton solve at 1-4 M unknowns.
- Whether the n/2n check fits on one GPU or needs the iterative path.
- Training time per epoch at 1e6 nodes with element subsampling, and the accuracy cost of subsampling.

## Needs Omar
- The design choice A or B.
- Every cluster submission (bsub/bkill) as before.
- Whether paper submission waits for round LS or the paper goes out with LS as future work and LS becomes the
  next paper.
