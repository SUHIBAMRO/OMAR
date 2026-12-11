#!/bin/bash
# revision_refcheck: Professor Rabczuk's question of 11 Dec 2026 -- is the 43,400-element reference converged enough?
# Re-scores the operator (production mesh) and the FEM ladder of job 3610717 against the 950,400-element and the Q20
# references and redoes the accuracy matching with the SAME times (job 3610717). No new FEM solve, no training.
# Pre-registration: omar_pfem/revision_results/refcheck_preregistration.json. Prepared for MANUAL submission.
#   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=120000]" \
#        -n 4 -W 06:00 -o revision_refcheck.%J.out -e revision_refcheck.%J.err < revision_refcheck_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_rc/Practical_Examples
python -u -m omar_pfem.revision_refcheck --run_dir /scratch/gole3157/pfem_run \
    --r47_dir /scratch/gole3157/pfem_run/revision_2026_12/r47_breakeven \
    --out_dir /scratch/gole3157/pfem_run/revision_2026_12/refcheck
