#!/bin/bash
# revision_shoulder_elementwise: Crashtral-style element-wise von Mises comparison in the groove-bottom and shoulder
# spheres and over the body, plus the absolute errors of the shoulder check (job 3555668). Descriptive, nothing scored.
# No training, no new FEM solve. Prepared for MANUAL submission.
#   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=120000]" \
#        -n 4 -W 06:00 -o revision_ew.%J.out -e revision_ew.%J.err < revision_shoulder_elementwise_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_ew/Practical_Examples
D=/scratch/gole3157/pfem_run/revision_2026_12
python -u -m omar_pfem.revision_shoulder_elementwise --run_dir /scratch/gole3157/pfem_run \
    --shoulder_json $D/shoulder_check.json --out_json $D/shoulder_elementwise.json
