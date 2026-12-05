# Resume point: autonomous verification workflow (paused 5 Dec 2026)

Work was paused on 5 Dec 2026 to return to the first paper (the PFEM/Transolver manuscript). Everything
below was complete, committed and pushed to `claude/claude-code-question-d307wp` at that moment. Nothing is
running locally or on the cluster. The full dated history is at the end of `PROJECT_STATUS.md`.

## 1. Where things stand

The programme comes from Professor Rabczuk's reply of 30 Nov
(`verification_workflow/correspondence/2026-11-30_reply_from_Rabczuk.txt`):
- point a: refinement strategy;
- point b: 3D;
- point c: GPU FEM, neural operators, platform;
- point e: KINN.

| Item | State | Main files (`Practical_Examples/omar_pfem/verification_agent/`) |
|---|---|---|
| a) Refinement strategy chosen by the agent | done, 5/5, wired into the loop | `refinement_strategy.py`, `refinement_strategy_score.json`, `autonomous.select_graded_strategy` |
| b) 3D: extruded sections, general CSG bodies, edge grading (clamped + re-entrant), mixed u-p (2D, 3D cube, general bodies) | done | `definition3d.py`, `general3d.py`, `mixed3d.py`, `general3d_score.json`, `mixed3d_score.json` |
| b) 3D problem definition from real papers | built and tested offline. Search rounds 11 and 12 found no feasible paper; the missing capabilities are listed. Per the advisor (27 and 30 Nov) they are listed, not implemented | `search_round12_score.json`, `capabilities.py` |
| c1) GPU FEM implementations | done | `gpu_fem_assessment.py`, `fem_selector.py`, `cluster_jobs/kinn_fem_result.json` |
| c1) Element choice on the GPU | done: GE1 TRUE, GE2 FALSE, GE3 FALSE | `element_study_gpu_score.json`, `cluster_jobs/element_study_gpu_summary.json` |
| c2) Neural operators on 8 platform classes A-H | done | `no_assessment_score.json` (A), `no_platform_{BC,D,EF,GH}_score.json`, `no_platform_models.py`, `no_platform_score.py`, `no_platform_compact.py` |
| c3) Dataset platform, classes A-H | done (8 classes) | `dataset_platform.py`, `no_runs/<class>/` |
| Choice between FEM and a trained neural operator | done. Leave-one-out M1-M3 TRUE; confirmatory M4-M5 TRUE on G and H (break-even 2,330 / 4,001 predicted vs 2,389 / 4,257 measured) | `method_choice.py`, `method_choice_*` |
| e) KINN vs GPU FEM | done | `kinn.py`, `kinn_vs_fem.py`, `kinn_vs_fem_score.json` |

Neural-operator classes. "Best" is the best architecture with its mean relative L2 error; the matched level and break-even are against CPU FEM.

| Class | Best | Matched CPU level | Break-even |
|---|---|---|---|
| A plate with hole (400 train) | DeepONet 3.0e-3 | 3 | 8,049 |
| B Cook panel | DeepONet 7.7e-3 | 3 | 3,096 |
| C L-bracket | DeepONet 1.0e-2 | 4 | 3,660 |
| D two holes | DeepONet 1.0e-2 | 6 | 636 |
| E square hole | DeepONet 6.2e-3 | 4 | 7,216 |
| F notched bar | DeepONet 4.4e-3 | 8 | 3,418 |
| G stepped plate | Transolver 8.1e-3 (DeepONet 9.4e-3) | 3 | 2,389 (DeepONet) |
| H cantilever with hole | FNO 5.9e-3 (DeepONet 6.5e-3) | 6 | 4,257 (DeepONet) |

## 2. Documents (advisor-facing)

- **Update document.**
  - Claude Doc `5964f36e-d929-4ede-9de5-e85518fec724`, tab `41d7c2a1-5ec1`, node `ba8489cd-e3c3`.
  - PDF: `verification_workflow/Autonomous_Verification_Workflow_Update.pdf`, 14 pages, dated "30 November to 5 December 2026".
  - Claims check `update_1203_claims.py`: 150/150.
  - Next steps in the document:
    1. extend the FEM/NO choice to other accuracy targets and to GPU FEM;
    2. add more classes.
- **Email draft.**
  - File: `verification_workflow/2026-12-03_email_DRAFT.txt`, updated 5 Dec, referring to 14 pages.
  - NOT SENT. Omar sends it himself; never contact the professor.
- **Master record.**
  - Claude Doc `da5951a5-865b-4774-9e58-66107dbc9818`, tab `b1edddce-2264`, node `3b6b7e16-4e34`.
  - PDF: `verification_workflow/MASTER_RECORD.pdf`, 28 pages.
- **PDF export.**
  - The export is too large and is saved to a tool-results file.
  - Decode it with `scratchpad/decode_export.py <export.txt> <out.pdf>`.
  - If the scratchpad was cleared, the export payload is base64 of the PDF.

## 3. Open items when resuming

1. Omar decides when to send the email and the 14-page PDF, as a reply in the thread of 30 Nov.
2. Wait for the professor's reply. Do not ask him again which missing 3D capability to add; he already answered on 27 and 30 Nov.
3. Possible next work, from the update's next steps:
   - FEM/NO choice for other accuracy targets and for GPU FEM;
   - more platform classes, towards "hundreds to thousands".
4. Cluster folders `~/OMAR_bc`, `~/OMAR_d`, `~/OMAR_ef`, `~/OMAR_el` and `~/OMAR_gh` can be deleted; their results are summarised in the repository.

## 4. How to run things (cluster rules)

- **Cluster access.**
  - No agent connects to the TU Ilmenau HPC. Jobs are prepared as bundles in `transfer/` and Omar submits them manually.
  - Guide him one step at a time:
    1. download from GitHub raw;
    2. `scp -O` from Windows PowerShell;
    3. `ssh gole3157@cslogin.tu-ilmenau.de`;
    4. `md5sum`;
    5. `tar xzf` into its own `~/OMAR_<tag>`;
    6. `bsub` from inside `Practical_Examples`;
    7. after `bjobs` is empty, `conda activate omar` and the printer.
  - The VPN is needed off campus. The cluster has no internet. The base env lacks numpy.
- **Bundles and printers.**
  - Bundle builders: `transfer/build_no_platform_*_bundle.sh`.
  - Compact printer: `python -m omar_pfem.verification_agent.no_platform_compact`.
  - Parse and score: `no_platform_score parse <paste> <TAG>` then `score <TAG>`.
- **Local generation.**
  - `python -m omar_pfem.verification_agent.dataset_platform run <class>` then `no_platform_models fem_cpu <class>`.
  - The container can restart and kill background jobs. Generation resumes from `pilot.json` and saved splits, so commit each file as it appears.
- **Pre-registration.** Always pre-register predictions before running. Label any later change as post hoc.
- **Billed LLM runs.** Only with Omar's approval. Round 12 cost USD 1.06.
