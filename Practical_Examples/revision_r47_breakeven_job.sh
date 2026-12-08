#!/bin/bash
# revision_r47_breakeven: Reviewer 4 comment 7 -- Table 30 recomputed from ONE configuration (operator on the 6,840-
# element production mesh, transferred), one reference (43,400 elements, as submitted), one GPU for every timing,
# FEM ladder solved now on the same GPU. Descriptive, no training. Prepared for MANUAL submission.
#   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=64000]" \
#        -n 4 -W 06:00 -o revision_r47.%J.out -e revision_r47.%J.err < revision_r47_breakeven_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_r47/Practical_Examples
python -u -m omar_pfem.revision_r47_breakeven --run_dir /scratch/gole3157/pfem_run \
    --out_dir /scratch/gole3157/pfem_run/revision_2026_12/r47_breakeven
