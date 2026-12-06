#!/bin/bash
# revision_groove_check: pre-registered check G1-G3 (omar_pfem/revision_results/groove_check_preregistration.json)
# of the stress level in the paper's groove evaluation region, on all 10 cached samples. No training, no new FEM
# solve (uses the existing caches and checkpoints in /scratch/gole3157/pfem_run). Prepared for MANUAL submission.
#   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=120000]" \
#        -n 4 -W 06:00 -o revision_gc.%J.out -e revision_gc.%J.err < revision_groove_check_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_gc/Practical_Examples
OUT=/scratch/gole3157/pfem_run/revision_2026_12/groove_check.json
python -u -m omar_pfem.revision_groove_check --run_dir /scratch/gole3157/pfem_run --out_json $OUT
