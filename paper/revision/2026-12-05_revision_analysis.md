# CAS-D-26-02380: Major Revision, analysis of 5 Dec 2026

- **Journal:** Computers & Structures.
- **Manuscript:** "Accuracy- and Hardware-Matched Comparison of GPU-Native Finite Element Solvers and Neural Operators for Hyperelasticity".
- **Submitted:** 17 Oct 2026; the commit for the submitted version is `c7ee6ac`.
- **Decision:** Major Revision.
- **Resubmission deadline:** 1 January 2027.

**Inputs** (all in `paper/revision/inputs/`):
- the reviews;
- Reviewer 3's report;
- the submitted PDF;
- the arXiv paper Professor Rabczuk sent.

**Professor Rabczuk's guidance**, from his email of 5 Dec, quoted by Omar:
1. Prepare a response letter first. He reviews it, then the corrections go into the revision.
2. Including all references requested by Reviewers 2 and 4 will probably satisfy them.
3. Either include one significantly more complex problem or state the limitations, as Reviewer 3 suggests.
4. Optionally, compare QoI errors in the manner of the arXiv paper (Crashtral) and include it in the revision.

## 0. Which manuscript version the revision starts from

`paper/main.tex` in the repository is not the submitted version. After submission (commits from 12 to 23 Nov), it was extended and corrected at Professor Rabczuk's request of 12 Nov. The diff against the submitted commit is 421 insertions and 358 deletions.

Changes in B3:
- B3 errors are now given against the 950,400-element reference: displacement 2.78%, energy 5.33%, reaction 1.38%.
- The accuracy-matched table was recomputed: up to 801x and 2,055x faster, break-even within 1,400 solves.
- A physics-informed vs data-driven comparison was added for B3.
- The groove stress is scored against a quadratic (Q20) reference: every surrogate exceeds 1,700%.
- The groove peak stress and stress concentration factor are shown not to converge satisfactorily.
- Region-averaged normal stresses are shown to be stable.
- The groove stress numbers were corrected after a stress-evaluation fix (status entries F1 and F2).

Corrections in B1/B2 text:
- the combined OOD shift is below the material-only shift in four of six cases (the submitted text said five);
- the material-fragility ranking was corrected;
- "30% less GPU time" (the submitted text said 21%);
- the Arruda–Boyce initial shear modulus is about 1.09 mu (the submitted text said "within a few percent").

**Recommendation:** revise from the current `paper/main.tex`. State the post-submission corrections openly in the response letter, as corrections found by the authors. The professor has seen these results; his "our 1000%+" refers to the more than 1,700% figure.

## 1. Reviewer comments and the action each needs

Notation:
- T = text only;
- C = new computation;
- D = decision needed from Omar and Professor Rabczuk.

| # | Comment | Type | Proposed answer |
|---|---|---|---|
| R2.1 | Motivation | T | Sharpen the introduction: a fair cost and accuracy comparison on equal hardware, including training and data costs. |
| R2.2 | Organise the abstract | T | Rewrite it, together with R4.2. |
| R2.3 | Practical applications | T | Many-query settings (design exploration, uncertainty quantification), and when FEM remains preferable. |
| R2.4 | FEM literature: 12 references (a)–(l) | T | Add all 12, as Professor Rabczuk advised. They concern FEM for vibration and stability of FG, porous and sandwich structures, p-version FEM and masonry homogenisation. Cite them in a short paragraph on the breadth of FEM applications. |
| R2.5 | Conclusions item by item | T | Rewrite the conclusions as numbered findings. |
| R3.1 | Errors are large (stresses); training kept short? | T (+C optional) | State plainly that the stress error is limited by the method and the resolution, not by a short budget. B3 trained for 50,000 iterations. The B1 patience study gave only a 7.8% relative gain at 2–3x the cost. Groove stress exceeds 1,700% for every training variant. Temper the claims. |
| R3.2 | Simple examples (coarse 2D, fixed geometry, small deformation) | T or C, D | Professor Rabczuk: one significantly more complex problem, or state the limitations. Option: limitations in the abstract, discussion and conclusions now, and the benchmark set for the agent paper. |
| R4.1 | What is new vs [16], [20]–[22] | T | Separate inherited ingredients (DEM objective, PFEM, Transolver, VINO) from the contributions: three GPU solvers, the accuracy- and hardware-matched protocol with independent references, and the evidence (break-even, OOD, resolution, MMS, PI vs DD). |
| R4.2 | Abstract has too many numbers; history mixed with method; protocol table | T | Short abstract with only the central results, each naming its reference. Final protocol first. Move the history (B2 fix attempts, superseded checkpoints) to a supplement. Add the table of result, checkpoint, training mesh, evaluation mesh, reference, metric and timing configuration. |
| R4.3 | Schematics for B1, B2, B3; B3 rocking axis, bonded interfaces, symmetry; mark the stress region; reference, predicted and error stress contours | T + C | Draw the schematics. The contour maps need the B3 checkpoint, the reference fields and a figure script (GPU/cluster). |
| R4.4 | Mechanical vs numerical origin of localised fields | T, D | Discuss the mechanism (groove geometry, bonded rigid core, rocking, near-incompressibility). Post-submission evidence: the groove peak and SCF do not converge, normal-stress averages do, and the Q20 SCF came out below 1. The word "stress-concentrating" needs a decision (Section 3). |
| R4.5 | Plane strain vs 2D constitutive laws | T | See Section 2: exact result, no reruns needed. |
| R4.6 | Sample-dependent normalisation changes the expected-loss weighting | T | The reviewer is right. Revise the claim: per-sample minimisers are unchanged, but the weighting of the shared-parameter objective changes. Explain the effect. |
| R4.7 | B3: errors from the fine-mesh query paired with production-mesh timing | C | Still present in the current `main.tex`: errors from querying the network at the fine-mesh nodes (`evaluate_B3_qois_finer.py`), timing 6.32 ms at 6,840 elements. Fix as in Section 4. Keep the Table 19 caveat in the abstract and conclusions. |
| R4.8 | Table 11 "Train_s/FEM" is the inverse | T | Correct: the column is FEM/Train_s (25.432/3.59 = 7.08). |
| R4.9 | Table 23 caption: N = 13 is a training resolution | T | Correct the caption. Distinguish a seen resolution from a zero-shot one. |

## 2. Reviewer 4, comment 5: checked symbolically (`paper/revision/constitutive_check.py`)

- **Neo-Hookean.** Eq. (5) with d = 2 is exactly the plane-strain reduction of the 3D law: I1_3D − 3 = I1_2D − 2, and J is unchanged. Linearised moduli are (mu, lambda) as intended.
- **Mooney–Rivlin.** Eq. (6) is exactly the plane-strain reduction of the 3D compressible Mooney–Rivlin law W = C10 (I1 − 3) + C01 (I2 − 3) − 2 (C10 + 2 C01) ln J + lambda/2 (ln J)^2, with C10 = c1 − c2 = mu/2 and C01 = c2 = mu/4. The symbolic difference is exactly 0, using I2_3D = I1_2D + J^2, the identity the reviewer gives. The 2D form is therefore consistent; it only needs to be stated. Its linearised plane-strain moduli are mu_eff = 1.5 mu (already in the text) and lambda_eff = lambda + mu (not in the text). At nu = 0.3 this gives E_eff ≈ 1.51 E and nu_eff ≈ 0.31.
- **Arruda–Boyce.**
  - Eq. (7) with Ī1 = J^(−1) I1 and d = 2 is not the plane-strain reduction of the 3D 8-chain law. It is an intrinsically 2D model.
  - Its linearised moduli are mu_eff = 1.0916 mu, which matches the current text's "about 1.09 mu", and lambda_eff = lambda − 1.0916 mu. The bulk term lambda/2 (ln J)^2 uses the Lamé constant, not the bulk modulus.
  - At nu = 0.3 this gives nu_eff ≈ 0.14 and E_eff ≈ 0.95 E.
  - The 3D plane-strain reduction would give mu_eff = 1.1483 mu and lambda_eff = lambda − 0.7655 mu.
  - Implication: the comparison of operator against FEM is unaffected, because both minimise the same energy. The interpretation of the sampled (E, nu) for Arruda–Boyce, and comparisons across materials, are affected.
  - Options (D):
    1. Declare Arruda–Boyce an intrinsically 2D model and report its effective moduli. Text only.
    2. Switch to the plane-strain reduction or a bulk-modulus split. This requires new training runs, FEM data and sweeps for both Arruda–Boyce cases.

## 3. Points the reviewers did not raise that should still be fixed or decided

Checked against the current `paper/main.tex`, which is the revision base.

1. **Section 2.4.** The coefficients (1/2, 1/20, 11/1050, 19/7000, 519/673750) are the five-term series of the 8-chain model (inverse Langevin expansion), not a Padé approximant. Replace "Padé series" with "series".
2. **Table 1 caption, line 434.** It says "441/625 nodes", but Section 4 says B1 and B2 use 21 x 21 = 441 nodes. Check the source for the 625 (25 x 25).
3. **Line 682.** It says "43.6 GB peak reserved". In Table 7, 43.6 GB is the peak allocated; the peak reserved is 53.5 GB.
4. **Discussion, line 2858.** It says "375–1,050 epochs". Table 10 has best epochs 475–850 and final epochs 675–1,050; 375 comes from the patience study.
5. **Figure 24 caption, line 1804.** It says "torch.compile, TF32 ... 2.29 s". Table A.6 gives compile+TF32 = 394 ms and eager FP32 = 2,292 ms. Either the label or the number is wrong.
6. **Line 1598.** It says "the operator at its best (3.69% at N=37)", but Table 16 gives B1 x NH at N = 37 as 5.25%. This may be a different set of 20 instances; check the source and state it.
7. **Line 1314.** It says "4.13x less peak memory than torch-fem's 69.2 GB". 69.2 / 17.14 = 4.04. 4.13 results only if 17,140.7 MB is converted with 1024. Use one unit consistently.
8. **Section 7.5.** It says "the reference uses 11 increments ... this port needed 21", but the breakdown counts 10 and 20 increments. Reconcile.
9. **Table 28.** The ± values are population standard deviations (n = 3). For example, the regional stress is 31.35 ± 12.45; the sample standard deviation is ± 15.25. State which, or switch. If the submitted Table 28 is still in the text, check it.
10. **B3 is called a "stress-concentrating groove"** in the title of Section 3.3, the abstract, the introduction and the Figure 1 caption. The post-submission Q20 analysis found an SCF below 1 at 47,040 elements, while the peak and SCF do not converge satisfactorily. The groove locally thickens the rubber wall. Decision: rename it, for example "a grooved core with a localised stress feature", or justify the term.
11. **B3 production mesh at the groove.** The production mesh (6,840 Hexa1) has about 828% regional stress error against the converged reference (Table 6), with only 6 Gauss points in the region. Any stress comparison at that mesh compares two under-resolved fields. Make this explicit; it relates to R3.1 and R4.4.
12. **Near-incompressibility.** B3 uses nu up to 0.49 with displacement-only Hexa1 under full integration, where volumetric locking is expected on coarse meshes. This is part of the "numerical origin" in R4.4. The post-submission Q20/P1 and F-bar results in `main.tex` already touch on this.
13. **Fairness of the 2D CPU FEM baseline (R3).** The native CPU FEM costs 25–62 s per 441-node sample (Table 1; assembly in Python dominates). An optimised CPU FEM solves such a problem in well under a second; in the platform study, scikit-fem + PARDISO takes 0.15–0.63 s per sample for P2 neo-Hookean 2D. Table 11 (break-even 52–1,245; speed-up 5,387–12,575x) therefore depends on a slow baseline. The GPU-native comparisons (Tables A.1–A.4 and 19) are the fairer ones. State this, or re-time with an efficient CPU solver.

## 4. Reviewer 4, comment 7: how to make accuracy and timing consistent

The current method (`evaluate_B3_qois_finer.py`) queries the network at the node positions of the 950,400-element mesh (about 980k nodes). Timing comes from the 6,840-element mesh (7,980 nodes, 6.32 ms).

Options:

**(a) Transfer.**
1. Predict on the production mesh.
2. Transfer the field to the reference mesh with the trilinear shape functions of the production mesh.
3. Integrate the errors on the reference mesh.
4. Use the production timing of 6.32 ms.

This is consistent and needs no new timing. The errors will change, because they will include the production mesh's own interpolation error.

**(b) Fine-mesh timing.** Time the network query at the fine nodes. The speed-ups would drop strongly, because Transolver cost grows with the number of query points.

**Recommendation:** report (a) as the main comparison and (b) as a supplement. Needs the B3 checkpoint, the cached 950,400-element reference and a GPU (cluster job). Re-derive the speed-up and break-even values afterwards.

## 5. The arXiv paper (Crashtral, Mistral AI, arXiv:2612.04257v1, 2 Dec 2026): facts checked

**Inference.**
- On 4 H200 GPUs, one frame of a 100M-node mesh takes 43 s (Fig. 12b; 4-GPU curve with markers).
- A 200 ms crash is 40 frames on a 5 ms grid, so about 29 min in total. Professor Rabczuk's "48 time frames" should read 40.
- Measured: 20M nodes in 9 s per frame on 1 H200; 40M nodes in 28 s on 1 GPU and 8 s on 4 GPUs. A full crash takes about 6 min (20M) and 5 min (40M) on 4 GPUs.

**Stress and strain outputs and metric.**
- One value per deformable shell element: von Mises stress and the maximum through-thickness effective plastic strain (Sec. 3.1). These are element-level values, not values at matched integration points.
- Errors are the relative L2 over elements per crash, averaged over crashes (App. F).
- Reported values:
  - Fig. 35 (fine-tuned models, rail sections): von Mises 0.16 / 0.20 / 0.36; plastic strain 0.41 / 0.47 / 0.67.
  - Table 20 (Pickup 3, 32 validation simulations): von Mises 0.317, plastic strain 0.546.
- So "about 40%" lies in their range: 16–36% for von Mises and 41–67% for plastic strain.

**Comparable metric in our work.** The present B3 metric matches the stress tensor at the Gauss points of the reference.
- Submitted version: 62% to 31% against the same-mesh FEM. The 1,683.6% figure is the naive signed-average metric, which was discarded.
- Current version: more than 1,700% against Q20 at the groove, and 13–17% in a control region away from the groove.
- An element-wise comparison in the Crashtral manner (per-element von Mises, or element maxima, relative L2 over elements) would need the B3 checkpoint, the reference and a GPU (C).

## 6. Decisions for Omar and Professor Rabczuk before the response letter is final

1. Revision base: the current `main.tex`, with the post-submission corrections, as recommended.
2. Arruda–Boyce: a declared 2D model (text only) or new runs.
3. Reviewer 3, comment 2: a more complex problem now, or limitations now and the benchmark set in the agent paper.
4. New computations to run on the cluster:
   - R4.7, option (a) and optionally (b);
   - R4.3, groove stress contours and error maps;
   - optionally, the Crashtral-style element-wise QoI comparison.
5. Whether to keep the term "stress-concentrating groove".
6. 2D CPU baseline: state its limitation, or re-time with an efficient CPU solver.
