# Round LS: large-scale study (millions of unknowns), plan (30 Dec 2026)

Omar chose the FULL version (finite elements AND neural operators at millions of unknowns), 30 Dec, after being told
it takes weeks and is not guaranteed. Nothing below has run yet. Every prediction is frozen before its data exist.

## Why the platform problems are small
Reference levels of the hand-made classes have 4,616 to 13,566 unknowns (gpu_timing_score.json, T4), and the
generated classes at most ~36,000 (17,979 nodes, the largest NB test mesh). "Millions" is 100 to 1,000 times that.
Over-refining a small class would be artificial: the coarse levels already meet the targets there. The study needs
classes that NEED millions of unknowns.

## DECISIONS (Omar, 30 Dec ~02:30): B = 3D bodies; the paper WAITS for round LS.

## 3D starting point (survey, 30 Dec)
- The six 3D classes of round Z3 (no_zoo3d.CLASSES3D: T1 plate with hole, C2 cube with cavity, C3 twisted cuboid,
  C4 hollow sphere, C5 grooved shaft, C6 L-bracket at a bolt hole) are trained at 4,851-10,097 nodes, and their FE
  level is NOT verified to the 2D criterion: the code says "a 1e-4 reference as in 2D is not affordable in 3D"
  (energy change to the next coarser level 6e-5 to 1.1e-2). Round LS makes it affordable: this is its first result.
- general3d.verify already has the 3D loop stages (singular edges -> graded meshes, MMS code check, five-level
  solution check on two mesh families); levels above MAX_DOF_3D were "left for the cluster".
- Nodes grow as ~41 n^3 for C5 (level 8: 17,942 nodes; level 20: 207,929); 1 M unknowns ~ level 24, 4 M ~ level 38.

## Solver probe (phase 0b, local, 4 CPUs; ls_probe.py -> ls_probe_C5_grooved_shaft.json; linear tangent of C5)
level  unknowns  assemble  direct(SuperLU)  AMG setup  AMG solve  CG iterations (rtol 1e-10)
  8      52,569     3.5 s     19.5 s           1.1 s      3.7 s     44
 12     151,959    12.3 s       -              3.8 s     20.5 s     40
 16     332,082    31.4 s       -              9.3 s    143.9 s     41   (time per iteration 3x the others: machine noise, to recheck)
 20     617,409    70.1 s       -             19.3 s     66.4 s     61
Peak memory 7.5 GB at 617,409 unknowns. Smoothed-aggregation AMG (pyamg, rigid-body modes) keeps 40-61 CG
iterations: usable at millions of unknowns on the CPU; a direct CPU solve is not (fill 26 already at 52,569).
Consequence: verification (n/2n, up to ~10 M unknowns) by AMG on CPU; data at the verified level by cuDSS on the GPU
if it fits (pilot) else AMG. Estimate (extrapolated, to be measured): ~2-3 min per linear solve at 1 M unknowns,
~20 solves per Newton solve -> ~1 h per sample on the CPU; GPU cuDSS unknown at this size.
pyamg must be installed in the cluster env (login node: pip install pyamg; it has network, as for pypardiso).

## Design choice (decided above: B)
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

## Phase 0 status (30 Dec 01:30 UTC): pilot READY, nothing submitted (guide: transfer/LS_PILOT.md)
- ls_solver.py: Newton-AMG (pyamg SA, rigid-body modes, CG/GMRES), load-step predictor, chunked tangent, CSR pattern
  computed once. Equals the 3D solver to 2e-16 / 6e-13 / 6e-14. Peak memory ~16.5 kB per unknown (was 48), so about
  9 M unknowns in the 150 GB budget.
- ls_compare.py: P2 tetrahedron mesh-to-mesh relative L2 difference. On C4 it tracks the exact error within 11 %.
- round_ls.py: the pilot (ladder 4-64, CPU + GPU, d(n/2, n), C4 exact error, guards, resumable, atomic writes,
  score LSP1-LSP10); round_ls_figures.py: `round_figures ls` (15 figure types).
- Pre-registration frozen 00:22 UTC + amendment 1 (01:11 UTC, before any cluster result).
- Bundle transfer/ls_pilot.tar.gz (md5 823031ca...), with the pyamg wheel (the cluster has no internet).

## Questions answered only by the pilot (risks)
- Largest 2D P2 system cuDSS factorises on 40/80 GB; time per Newton solve at 1-4 M unknowns.
- Whether the n/2n check fits on one GPU or needs the iterative path.
- Training time per epoch at 1e6 nodes with element subsampling, and the accuracy cost of subsampling.

## Needs Omar
- (done 30 Dec) design choice B; the paper waits for LS.
- Pilot: upload the bundle, `ls_setup.sh check` (read-only), then with his OK `ls_setup.sh install` and the bsub line
  (transfer/LS_PILOT.md).
- Every cluster submission (bsub/bkill) as before.
