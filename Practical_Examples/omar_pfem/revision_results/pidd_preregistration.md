# Pre-registration: PINO vs. DDNO vs. FEM, seven cases, all QoIs (written 14 Dec 2026, before any run)

Request (Professor Rabczuk, 14 Dec 2026, second message): "a table comparing PINO, DDNO and the fastest available FEM
solver (CPU or GPU) across all seven cases (B1/B2 with three materials each, plus B3) for all QoIs."

## Fixed before the run

**Samples.** The paper's existing held-out samples: dataset indices 800-849 of each 2D dataset (the 50 samples of the
same-mesh QoI table, `point5_results/`, `--ntrain 800 --ntest 50`). B3: the 10 held-out samples of all B3 tables.

**PINO.** The final checkpoint of each case, exactly the ones behind the paper's QoI table (Google Drive paths in
`point5_results/README.md`; md5 in the job README). Not retrained.

**DDNO (2D).** Same architecture, same dataset file, the same 800 training samples (indices 0-799), 75,000 optimizer
steps, batch size 8, `train_data_driven.py`. Two recipes, both trained: (a) Adam matched to the PINO run
(`--match_pi_optimizer 1`), (b) AdamW + one-cycle (`--match_pi_optimizer 0`), defaults otherwise, seed 0.
Checkpoint selection uses samples 850 to 999 only (`--select_skip 50`), never the 50 evaluation samples.
**The DDNO column of the main table is the recipe with the lower selection error** (`best_val_rel_L2` in its own
`data_driven_*.json`), which is fixed before the evaluation runs; the other recipe is reported in the appendix/JSON.

**FEM.** The finite-element solution on the same N=21 mesh as the operators (the mesh whose fastest solve is the
efficient CPU solver: 0.29-0.53 s for one sample, 18-34 ms per sample with 16 in parallel, Section 6.3; these
measured times are quoted, not re-measured).

**Reference.** One fine finite-element solution per sample on a nested N=201 mesh (10x refinement per direction),
of the same continuous problem: E, nu and the load are rebuilt from the dataset exactly as the generator defines
them (bilinear interpolant of the stored grid values; B2 pressures recovered from the stored consistent forces).

**QoIs** (all relative, mean over the 50 samples; median, std and max also stored): L2, H1 semi-norm, tangent energy
norm, PK1 stress field (relative L2), peak PK1 at the reference's own peak point, Cauchy stress in a fixed region
(radius 0.15) around that point (weighted average and 99th percentile), support reaction resultant (B1: bottom
edge; B2: constrained component on each symmetry edge). The same-mesh errors against the stored N=21 solution
(the paper's existing definition) are also stored for PINO and DDNO.

**Comparison rule.** For each case and QoI, method X is "better" than Y if its mean error is lower AND a two-sided
paired Wilcoxon signed-rank test over the 50 samples gives p < 0.05; otherwise "no significant difference".
No correction is applied for multiple comparisons; the number of comparisons is stated with the table.

**B3 row.** Not re-run: existing results of jobs 3470922/3470933/3470944 (`revision_results/common.json`,
`results_*.json`), FEM 6,840 elements, PINO and five DDNO variants on the 6,840-element production mesh, all against
the 950,400-element reference. These numbers were already seen (November manuscript and December revision), so
the B3 DDNO choice cannot be blind. Reported: the variant designated as the DDNO baseline in November
("rel_l2, N=200 labels", the break-even baseline), plus the other four variants in full.

## Sanity checks (a case failing one is flagged, not silently dropped)

- S1: FEM(N=21) on the rebuilt problem reproduces the stored N=21 solution to <= 1e-4 (relative L2), every sample.
- S2: PINO's same-mesh mean H1 error reproduces the paper's point5 value to <= 1e-3 relative.
- S3: on the first 5 samples, an N=101 solution is within 1/3 of FEM(N=21)'s H1 error of the N=201 reference.
- S4: every Newton solve's independently checked relative residual is < 1e-6.

## Predictions (written before the run)

- P1: FEM(N=21) has a lower mean error than both PINO and DDNO in every 2D case for L2, H1, energy, stress field and
  reaction (from the existing sweeps: e.g. B1xNH at N=21, FEM 3.19% vs. operator 15.46% in H1). The peak and the
  regional stress near a corner singularity are excluded from this prediction.
- P2: No directional prediction for PINO vs. DDNO; the November B1xNH result (ranking depends on the recipe) is
  expected to be case-dependent.
