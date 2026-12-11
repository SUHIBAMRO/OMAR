#!/bin/bash
# revision_mixed_compare: run AFTER all three mixedup array elements have finished. Evaluates the displacement-based
# references, the production FEM solution and the operator at the shoulder check's common points and compares them
# with the mixed references; scores mixed_up_preregistration.json (MX1-MX4). No new solve, no training.
#   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=120000]" \
#        -n 4 -W 04:00 -o revision_mixed_compare.%J.out -e revision_mixed_compare.%J.err < revision_mixed_compare_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_mx/Practical_Examples
python -u -m omar_pfem.revision_mixed_compare --run_dir /scratch/gole3157/pfem_run \
    --mixed_dir /scratch/gole3157/pfem_run/revision_2026_12/mixed_up \
    --out_json /scratch/gole3157/pfem_run/revision_2026_12/mixed_up/mixed_compare.json
