# Proposals, 26 December 2026: from "fast operators" to certified, self-deciding surrogates

Omar asked (26 Dec, after the agent rounds CB/CF/CE/ST/QA): search outside as well, compare with other groups'
methods, and propose additions that are a step change. Nothing here is started; Omar chooses.

## Anchor: Professor Rabczuk's own long-term programme (his email, recorded in PROJECT_STATUS.md, point 6)

- A1 a-priori: tell before solving whether a model / discretization / operator will meet prescribed QoI tolerances.
- A2 "more realistic": goal-oriented a-posteriori error estimation, the neural-operator solution as primal
  approximation, QoI-specific estimators from the residual and an adjoint (first by FEM, later cheaper).
- B large database built by active learning (which expensive simulation next), multi-fidelity choice (which
  fidelity), meta-learning (transfer across problems), later sequential decisions (refine? request a high-fidelity
  run? switch model? accept the prediction?).
- His three resolutions: label FEM resolution, operator training resolution, inference resolution.
He wrote that this was "not asking for work product now". Prototypes with pre-registered predictions on our
platform would therefore be ahead of what he asked.

What we already have that these build on: CE (reference-free certificate, one Newton step; CE-bc post hoc: 96.8%
within a factor 2, 0 false accepts, cost 7.4%, error after the step about 10 times lower), CF (conformal risk
control, 48,984 decisions), the memory (predicts the FEM level before solving), NB (4,082 verified classes; 400
classes with 1,200 samples; operators on 400/200 classes, still running), active_learning.py (multi-fidelity AL on
the lamina, GP surrogate), AR/AR2 repair, WS/WS2 (warm start not faster on graded meshes).

## Literature found (26 Dec; abstracts/search summaries, full papers to be read before citing numbers)

| topic | work | relation to us |
|---|---|---|
| DWR with neural networks | Chakraborty, Wick, Zhuang, Rabczuk, "Multigoal-oriented dual-weighted-residual error estimation using deep neural networks", arXiv:2112.11360 | Professor Rabczuk's own line: networks as primal/adjoint solvers in DWR; nobody (in the search) applies DWR to neural-OPERATOR predictions with complete costs |
| DWR, NN adjoint | Roth, Schröder, Wick, SN Appl. Sci. 2022 (arXiv:2102.12450) | adjoint by a network vs FEM adjoint |
| Newton-step correction of operators | Cao, O'Leary-Roseberry, Jha, Oden, Ghattas, JCP 2023 (arXiv:2210.03008); Jha, arXiv:2306.12047 | exactly our CE-bc step; quadratic error reduction near the solution; tested on hyperelasticity; no break-even with complete costs, no graded meshes, no stress QoIs |
| conformal UQ for operators | Ma, Azizzadenesheli, Anandkumar (UQNO, arXiv:2402.01960); Millard et al. arXiv:2509.04623; Stent & Boullé arXiv:2608.28515 | guaranteed pointwise/field bands; we have conformal only for the FEM level choice |
| guaranteed surrogate/solver routing | arXiv:2603.14623 (conformal routing, risk guarantee); arXiv:2605.28317 (solver fallback by error estimate) | the "accept or solve" decision with a finite-sample guarantee; not yet for FEM + operators with a physics certificate |
| active learning for neural PDE solvers | Musekamp et al., AL4PDE, ICLR 2025 (arXiv:2408.01536) | AL lowers average and especially worst-case errors; acquisition by model uncertainty, not by a physics certificate |
| multi-resolution active learning | Li et al., MRA-FNO, AISTATS 2024 (arXiv:2309.16971) | chooses sample AND resolution per step = Professor Rabczuk's point B |
| multi-fidelity operators | Howard et al., JCP 2023 (arXiv:2204.09157); Lu et al. 2022 | cheap low-fidelity labels + few high-fidelity; not tested on hyperelastic stress QoIs with verified label errors |
| geometry-general operators | GAOT (arXiv:2505.18781), GINOT (arXiv:2504.19452), DIMON (Yin et al. 2024), Geom-DeepONet (arXiv:2403.14788) | one model for many geometries; mostly fluids; our NB has 400 geometries x 1,200 verified samples |
| fair comparisons | McGreivy & Hakim, Nature Machine Intelligence 6 (2024), doi:10.1038/s42256-024-00897-5 | 79% of ML-for-PDE papers use weak baselines; reporting bias; our platform does the opposite (optimised GPU FEM, equal accuracy, refuted predictions reported) |
| a-priori operator bounds | Lanthaler, Mishra, Karniadakis (arXiv:2102.09618); Gopalani et al. (arXiv:2205.11359) | theory constants not computable in practice; an empirical predictor with a conformal guarantee is the usable form |
| advisor's newest work | Zhu, Zhang, Rabczuk, "WINO: a weak-form physics informed neural operator for hyperelasticity on variable domains", arXiv:2605.24651 (May 2026) | data-free PI operator + phi-FEM, prediction as initial guess for the nonlinear solver; relates to our WS/WS2 and PH rounds (not read in full) |
| LLM agents for FEA | FEABench (Mudur et al., arXiv:2504.06260): agents solved none of the Gold problems completely | external context for the agent; COMSOL-based, not directly runnable here |

## Proposals (ranked: step change x fit to his programme x feasibility)

1. **QC, goal-oriented certificate for operator predictions (his A2).** For each prediction: DWR estimate of the
   error in each QoI (reaction/tip displacement, strain energy, local von Mises at the hot spot) with the adjoint
   from the SAME tangent factorization the CE step already computes (one extra back-substitution), then a cheap
   adjoint on a coarse FEM level and, later, an operator adjoint. Measure QoI effectivity, cost, and calibrate a
   guaranteed accept rule (conformal). Local CPU, stored data (633 predictions of CE). About 1-2 days.
2. **TS, certified "trust or solve" policy (his B, sequential decision).** Per query choose: accept the operator /
   operator + one Newton step / FEM level n / full solve, minimizing cost with a finite-sample risk guarantee
   (Learn-then-Test / conformal risk control) using the CE/QC certificates and the memory. Local. 1-2 days after QC.
3. **NC, Newton-corrected operator with complete costs (Cao et al. 2023 on our platform).** Operator + one step as
   the delivered product: accuracy in stress vs FEM levels at matched cost, new break-even. Local, stored data.
   Half a day. Honest expectation: FEM may still win; either way it closes the question.
4. **MF, label fidelity and multi-fidelity training (his three resolutions + B).** Train on coarse-FEM labels with
   verified errors + few references; accuracy vs data cost; break-even change. Local small scale, cluster for scale.
5. **AL, certificate-driven active learning (his B).** Acquire training samples where the reference-free certificate
   is largest (no labels needed to choose), vs random and vs ensemble uncertainty (AL4PDE), at equal cost.
   Local small scale (CPU DeepONets about 1 s per epoch).
6. **AP, a-priori accuracy predictor for operators (his A1).** From NB's operator results on 400/200 classes:
   predict an operator's QoI error on a new class from class features before training, with a conformal
   guarantee, as the memory already does for FEM levels. Needs the NB results (cluster, running).
7. **GG, one operator for many geometries (meta-learning).** One model trained on NB's 400 classes, tested on
   unseen classes zero-shot and with few-shot fine-tuning; break-even shared across classes. GPU cluster, days;
   largest visible effect, least certain outcome.
8. **Paper framing (1 hour).** A table showing how the platform meets McGreivy & Hakim's criteria (strong
   baseline, equal accuracy, complete costs, negative results), and the citations above.
9. **WINO claims on our platform (optional, Omar decides).** As done for PFEM (WS2) and NOWS: test the published
   warm-start/accuracy claims under our conditions. It is the advisor's own paper: only with Omar's explicit choice.

Not recommended now: FEABench-style agent benchmark (COMSOL), formal a-priori bounds (constants not computable).
