# Minimum requirements for a neural-operator comparison (reconstruction, 21 Dec 2026)

**Status.** Professor Rabczuk's email of 5 December asks the agent to "go through our minimum NO requirement
document and know when e.g. to neglect MMS". That document has not been received yet.

This list is a reconstruction, built from four sources:
- the two emails of 30 November and 5 December;
- the evaluation used in the first paper;
- the CRASHTRAL protocol (`verification_workflow/references/crashtral_evaluation_notes.md`).

When the group's document arrives, its items replace or extend this list, and the checks are run again.

**How the agent uses it.** `no_requirements.py` looks in the stored result files of every class for the evidence of each requirement. It writes one status per requirement to `no_requirements.json`:

- **MET**: the evidence exists and satisfies the requirement.
- **NOT MET**: the evidence exists and shows a violation. This is a finding about a method, not missing work.
- **MISSING**: no evidence exists yet.
- **N/A**: the requirement does not apply.

## Requirements

| Id | Requirement | Source | Evidence the agent checks |
|----|-------------|--------|---------------------------|
| NR1 | Reference data numerically verified by mesh refinement to a stated criterion; the evidence is kept | email 30 Nov, CRASHTRAL | pilot: candidates tried, relative L2 between n and 2n ≤ 1e-4 |
| NR2 | Code verification by MMS once per formulation; per-class MMS only where it can test something new, otherwise neglected with the reason | email 5 Dec | `knowledge.CODE_VERIFIED`, `knowledge.verification_plan(cls)` |
| NR3 | Coarsest resolution that still captures the physics; training on coarser data tested | email 5 Dec | reference = first adequate candidate; trainings on `train_L*` |
| NR4 | Full set of QoIs, not only mean displacement L2: H1, energy, stresses, reaction forces | email 5 Dec, first paper, CRASHTRAL | per-sample QoI rows of every operator |
| NR5 | Local and worst-case errors: local displacement and von Mises away from singular corners; maximum over the test samples | email 5 Dec, first paper, CRASHTRAL | `local_u`, `local_vm`, mean and maximum |
| NR6 | Physically admissible predictions: no inverted elements, so energy and reaction are finite | first paper | share of test samples with a non-finite energy |
| NR7 | Comparison at matched physical accuracy: the FEM level matched per QoI on the same reference | emails 30 Nov and 5 Dec | coarse-FEM QoIs at levels 2–8 (`qoi_fem_coarse.json`) |
| NR8 | Baseline is a genuinely optimised GPU FEM, timed, and checked against an independent solver | emails 30 Nov and 5 Dec | fem_fast or round-NG bench, agreement with scikit-fem to 1e-6 |
| NR9 | Complete costs: data generation, training, inference and break-even | emails 30 Nov and 5 Dec, first paper | break-even per QoI (`no_zoo_breakeven.py`, `round_ng.py`) |
| NR10 | Zero-shot resolution transfer; independence of the training and inference meshes | email 5 Dec, CRASHTRAL | evaluation on the other inference meshes (`test_M*`) |
| NR11 | Fair comparison: several architectures, the same data, an equal tuning budget, at least two seeds | email 5 Dec, CRASHTRAL | finals per architecture and seed |
| NR12 | Statistical uncertainty of the comparison | CRASHTRAL | 95% bootstrap interval of the mean relative L2, best two operators |
| NR13 | Predictions pre-registered before the data; post-hoc changes labelled | project rule | freeze time or frozen-code hashes, otherwise git order |
| NR14 | Data efficiency: learning curve over the number of training samples | CRASHTRAL | learning-curve runs |
| NR15 | FEM and operators also compared against exact (manufactured) solutions on the class's geometry, so that the accuracy of the refined FEM reference itself is known | email 21 Dec | rounds MS (2D) and MS3 (3D) |

NR2, NR13 and NR14 are checked once for the whole programme. All other requirements are checked per class.

## When MMS is neglected (NR2)

MMS verifies the **code** of a formulation. It does not verify a mesh for a particular class.

The agent therefore runs MMS once for each new formulation:
- 2D and 3D displacement formulations;
- mixed u-p formulations, with an independent, bounded manufactured pressure, because λ ln J is unbounded near incompressibility;
- each new material, for example Mooney-Rivlin and Arruda-Boyce (20 December).

It does not repeat MMS for a new geometry of an already verified formulation. The reason is recorded for each class. There are two cases:
- **Stress-singular corners.** A smooth manufactured solution would not test them, so the class is verified by mesh refinement with grading at the rate-limiting corners.
- **Smooth classes.** Refinement against the reference criterion is enough.

## Current result (8 classes of round Z)

- NR1–NR5 and NR7–NR12 are **MET** on all 8 classes.
- NR6 is **NOT MET** on 7 of 8 classes. Every operator produces inverted elements near the stress-singular corners in some test samples, so energy and reaction are not finite there. Only class A has none. This is the finding behind "energy and reaction fail" in round Z.
- Programme level: NR2 MET (6 formulations code-verified), NR13 MET (62 pre-registrations), NR14 MET (learning curves on class A).

The classes of round NG (24 generated classes) are added automatically when their results exist.
