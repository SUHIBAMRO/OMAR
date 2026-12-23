#!/bin/bash
# vb: round VB models (vb_preregistration.json), index 1-36 = family x architecture x seed (round_vb.task_of);
# 4 models with 1,000 samples, and for seeds 1 and 2 the same 4 with 100 samples. Resumable (finished models are
# skipped). Starts after vbdata. MANUAL submission (one line):
#   bsub -J "vb[1-36]%8" -w "ended(vbdata)" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu87 makalu91 makalu94 makalu96" -R "span[hosts=1] rusage[mem=64000]" -n 4 -W 24:00 -o vb.%J.%I.out -e vb.%J.%I.err < vb_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -u -m omar_pfem.verification_agent.round_vb gpu ${LSB_JOBINDEX:-1} --device cuda
echo "JOB vb ${LSB_JOBINDEX:-1} DONE"
