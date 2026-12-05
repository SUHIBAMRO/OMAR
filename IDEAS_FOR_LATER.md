# Ideas for later (parked, not part of the current revision)

## 1. Neural operator as the starting point of FEM (warm start): fast AND accurate

Parked on 5 Dec 2026 by Omar, to look at again after the revision of CAS-D-26-02380.

**Idea.** The trained operator gives an approximate solution in milliseconds. That prediction is used as the
initial guess of the FEM Newton iterations at full load, so FEM converges to its own solution. The final
accuracy is that of FEM by construction; the saving is in Newton iterations and load steps.

**First test (exploratory, not pre-registered), 5 Dec 2026.**
- Script: `Practical_Examples/omar_pfem/verification_agent/warm_start_study.py`.
- Result: `.../warm_start_study/warm_start_result.json`; model `.../warm_start_study/deeponet_A.pt`.
- Setup:
  - platform class A (plate with a hole, Neo-Hookean);
  - DeepONet trained on 400 samples, CPU, 400 epochs (test rel. L2 0.36%);
  - P2 reference mesh (level 16);
  - 25 test samples;
  - the same absolute Newton tolerance for every variant.

| Variant | Newton iterations | Time |
|---|---|---|
| From zero, 4 load steps (production setting) | 12.08 | 2.36 s |
| From zero, 1 load step (control) | 3.76 | 0.71 s |
| From the operator's prediction, 1 load step | 3.04 | 0.58 s |

**Findings.**
- No failure in 25 samples.
- The warm-started solution equals the production FEM solution to 1.3e-11.

**Reading.**
- Most of the 4x comes from dropping load steps. That is possible here only because the problem is mildly nonlinear.
- The operator's own contribution is about 19% fewer Newton iterations (3.76 to 3.04).
- Newton needs 2 to 3 iterations even very close to the solution, so on easy problems the gain is capped.

**Where it could matter: hard problems where FEM must use many load steps.**
- **B3 is the natural first test.**
  - Nearly incompressible rubber, nu up to 0.49.
  - FEM uses 11 increments.
  - Its checkpoints and holdout set are on the cluster in `/scratch/gole3157/pfem_run`.
  - Plan: start Newton at full load, or at 2 increments, from the physics-informed prediction. Then compare iterations, time and robustness with the 11-increment FEM. No training is needed.
  - Possible gain, to be measured: 5 to 10x at FEM accuracy.
- **Also worth testing:**
  - larger loads or near-incompressible platform classes, where the from-zero single step fails;
  - the GPU solvers (TensorMesh, cuDSS);
  - the break-even including the operator's training cost.

**Related idea: submodelling.** The operator gives the global field. A small fine FEM model around a stress
concentration (for example the B3 groove), driven by the operator's boundary displacements, would give the
accurate local stress at the cost of a small local model.

**Status:** parked. Possible topic for the next paper (agents / FEM vs neural operators). Not for the
current revision.
