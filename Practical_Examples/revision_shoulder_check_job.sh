#!/bin/bash
# revision_shoulder_check: pre-registered check S1-S5 (omar_pfem/revision_results/shoulder_check_preregistration.json),
# requested by Professor Rabczuk on 7 Dec 2026: errors at identical physical points with one quadrature for every
# solution, convergence of the shoulder stresses (6,840 / 43,400 / 950,400 / Q20), deviatoric and hydrostatic parts,
# absolute errors and errors normalised by the body-mean von Mises stress. No training, no new FEM solve (uses the
# existing caches and checkpoints in /scratch/gole3157/pfem_run). Prepared for MANUAL submission.
#   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=120000]" \
#        -n 4 -W 06:00 -o revision_sc.%J.out -e revision_sc.%J.err < revision_shoulder_check_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_sc/Practical_Examples
OUT=/scratch/gole3157/pfem_run/revision_2026_12/shoulder_check.json
python -u -m omar_pfem.revision_shoulder_check --run_dir /scratch/gole3157/pfem_run --out_json $OUT
