# Release: autonomous verification workflow for FEM and neural operators (hyperelasticity)

Prepared 22 Dec 2026 for the public release asked for by Professor Rabczuk ("We need to make all data available
so that everyone can reproduce it"). The license and the place of publication (Zenodo records and/or a
university repository) are to be decided by Omar Amro and Professor Rabczuk before anything is published.

## What is released

| Part | Where | Size |
|---|---|---|
| Code (FEM solvers, verification agent, operators, scoring) | `Practical_Examples/omar_pfem/` in this repository | small |
| Class specifications (6,156 generated classes + 8 hand-made) | `verification_agent/generated_classes.json`, `dataset_platform.py` | 4 MB |
| Pre-registrations (70) and scores (52) with SHA-256 | `release/inventory.json`, `release/REPRODUCE_TABLE.md` | < 10 MB |
| Data manifests (references, timings, exclusions, seeds) | `verification_agent/*_runs/`, `no_runs/*/*.json` | ~ 40 MB |
| FE data (nodes, elements, displacements; npz) | cluster, packed by `Practical_Examples/release_pack_job.sh` into <= 40 GB parts | ~ 100 GB after rounds NB/V4 |

## How to reproduce

1. Environment: Python 3.11, the versions pinned in `verification_agent/requirements-ci.txt`, PyTorch with CUDA
   for the operators and cuDSS (nvmath-python) for the GPU FEM.
2. Every data set can be regenerated instead of downloaded: the classes are fixed by `generated_classes.json`,
   the samples by Latin hypercube seeds stored in each manifest, the reference mesh by `pilot.json`. Example (one
   generated class): `python -m omar_pfem.verification_agent.class_generator range 1157-1157`, then
   `python -m omar_pfem.verification_agent.platform_data block 1`.
3. Every score is recomputed from the stored results with the command in `REPRODUCE_TABLE.md` (run from
   `Practical_Examples/`). The pre-registration of each round records its freeze time before the data existed.
4. The cluster job scripts (`Practical_Examples/*_job.sh`) and the step guides (`transfer/*.md`) give the exact
   commands, queues and resources used.

## Data card

See `DATA_CARD.md`.
