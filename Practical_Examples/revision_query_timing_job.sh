#!/bin/bash
# revision_query_timing: Professor Rabczuk, 14 Dec 2026, point 4 -- operator inference time at the production mesh,
# the 43,400-element mesh and the 950,400-element reference mesh, in ONE run on ONE A100 80 GB (as job 3610717).
# Reads cached references only; aborts on a missing cache or on a GPU whose name lacks "80GB". ~5 min.
# Prepared for MANUAL submission (one line):
#   bsub -gpu "num=1:mode=exclusive_process:gmem=70G" -q BatchGPU -R "a100 span[hosts=1] rusage[mem=64000]" \
#        -n 4 -W 01:00 -o revision_qt.%J.out -e revision_qt.%J.err < revision_query_timing_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_qt/Practical_Examples
python -u -m omar_pfem.revision_query_timing --run_dir /scratch/gole3157/pfem_run \
    --out_json /scratch/gole3157/pfem_run/revision_2026_12/query_timing/query_timing.json
