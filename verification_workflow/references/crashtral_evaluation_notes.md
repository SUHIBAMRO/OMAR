# CRASHTRAL (arXiv 2612.04257, 2 Dec 2026): how it evaluates, and what our round Z already covers

Source: the PDF Omar uploaded on 18 Dec 2026 (62 pages). Professor Rabczuk's reply of 5 Dec asks to compare
operators "not only on mean displacement L2 errors", with "H1 errors, energy, stresses, reaction forces and
relevant engineering QoIs, local and worst-case errors, similar to our first paper and what has been done in
CRASHTRAL".

The setting is very different from ours: explicit crash dynamics, about 1M nodes, data-driven, 55k simulations.
What carries over is the evaluation protocol, not the model.

## What CRASHTRAL measures (section and page)

| # | Measure | Where |
|---|---------|-------|
| C1 | Displacement L2 error, mean over test trajectories; also relative displacement L2 | 5.1, p. 12; 5.3 |
| C2 | Element quantities: von Mises stress and plastic strain (losses and errors per quantity) | 3.3, A.1; 6.2 |
| C3 | Bending error: area-weighted fold-angle error between adjacent shells, also restricted to the crushed zone (shape fidelity, invariant to rigid motion) | I.3, p. 49 |
| C4 | Engineering QoIs: OLC, peak 5 ms deceleration, ΔV (mean relative error); 8 cabin-intrusion measures (MAE); ISO/TS 18571 rating of time histories | 7, I.2, p. 48 |
| C5 | Severe-case subset: OLC error over the most severe third of the crashes | I.2, Fig. 28 |
| C6 | 95% bootstrap intervals over test crashes, to decide whether two models really differ | I.2 |
| C7 | Paired per-case comparison: Elo / Bradley-Terry rating; a game per test crash, won by the lower error, a draw within 1% | 6.3, G |
| C8 | Fair baselines: Transolver, Transolver++, Transolver-3, GeoTransolver, CrashSolver, SMART, MGN-T; each tuned (learning-rate screening), three sizes S/M/L, matched optimizer updates; accuracy against training FLOPs (Pareto) | 5.1, H |
| C9 | Data-efficiency multiplier: training simulations needed for a target error, read off fitted learning curves y = E + A N^-α | 5, 5.3 |
| C10 | Resolution transfer (fine-tuning on a 10x finer mesh) and transfer to unseen geometries | 5.3.1, 5.3.2 |
| C11 | Quality gate on the reference data (energy balance, hourglass, added mass ≤ 10%) | 4 |

## Our round Z against this list

Already covered:

- **C1:** rel_L2.
- **C2:** Cauchy stress L2 and local / peak von Mises. There is no plasticity in our problems.
- **C4:** reaction resultant and moment, point values. These play the role of the engineering QoIs for static hyperelasticity.
- **C10:** zero-shot to coarser and finer inference meshes, and training on coarser data (Z8, Z9).
- **C11:** our quality gate is stronger: every reference is verified by mesh refinement.
- **C9:** partly. There is a learning curve on class A (50 to 400 samples) and slopes (Z5), but no fitted E + A N^-α and no "samples needed for a target error".
- **C8:** partly. All architectures had the same tuning budget (8 trials), but there is one model size each and no accuracy-versus-cost plot.

Not yet done. These can be computed from data we have or will have: the per-sample QoIs in no_zoo_runs/final/*.json come back in round_ZM_results.tar.gz.

| Gap | What we would add | Cost |
|-----|-------------------|------|
| C6 | 95% bootstrap intervals over test samples for every class, architecture and QoI | local, minutes |
| C7 | Paired per-sample win rates or Bradley-Terry ranking of the architectures (draw within 1%) | local, minutes |
| C5 | Error over the most loaded third of the test samples (largest load magnitude) | local, minutes |
| C9 | Fit E + A N^-α to the class-A curves; samples needed for a target error per architecture | local, minutes |
| C8 (cost) | Accuracy against training time and parameter count (Pareto), from train_s and n_param | local, minutes |
| C3 | Shape fidelity: share of inverted elements, and error of the element deformation (H1 seminorm already measures gradients) | local, small |
| C8 (archs) | Further architectures: Transolver++, Transolver-3, GeoTransolver, SMART, MGN-T; three model sizes | cluster job |

Everything beyond the pre-registered Z1-Z9 would be labelled exploratory (not pre-registered), unless it is
registered before the run.
