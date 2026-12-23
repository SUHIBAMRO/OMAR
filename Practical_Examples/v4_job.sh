#!/bin/bash
# v4: round V4 on the GPU (v4_preregistration.json): index 1-6 = part R (12 operators of one manufactured family,
# exact-field evaluation at six levels, OOD, early-stopping audit), 7-9 = part B (batch/memory sweeps of the
# operators and the optimised FEM on classes B, C, F). Resumable. MANUAL submission (two lines; part B needs no data):
#   bsub -J "v4[1-6]" -w "ended(v4data)" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu87 makalu91 makalu94 makalu96" -R "span[hosts=1] rusage[mem=64000]" -n 4 -W 24:00 -o v4.%J.%I.out -e v4.%J.%I.err < v4_job.sh
#   bsub -J "v4[7-9]" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu87 makalu91 makalu94 makalu96" -R "span[hosts=1] rusage[mem=64000]" -n 4 -W 24:00 -o v4.%J.%I.out -e v4.%J.%I.err < v4_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -u -m omar_pfem.verification_agent.round_v4 gpu ${LSB_JOBINDEX:-1} --device cuda
python -m omar_pfem.verification_agent.round_v4 compact > ~/v4_compact_${LSB_JOBINDEX:-1}.txt
echo "JOB v4 ${LSB_JOBINDEX:-1} DONE"
