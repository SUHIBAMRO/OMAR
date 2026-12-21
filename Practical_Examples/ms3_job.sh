#!/bin/bash
# ms3: round MS3 on the GPU, array index 1-6, two 3D MMS classes each: fem_fast3d timing at all levels, then
# deeponet and transolver_film (seeds 0, 1) with errors against the exact field. Resumable. After ms3data.
# MANUAL submission (one line):
#   bsub -J "ms3[1-6]" -w "ended(ms3data)" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu91 makalu94 makalu96" \
#        -R "span[hosts=1] rusage[mem=48000]" -n 4 -W 24:00 -o ms3.%J.%I.out -e ms3.%J.%I.err < ms3_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -u -m omar_pfem.verification_agent.round_ms3 gpu ${LSB_JOBINDEX:-1} --device cuda
python -m omar_pfem.verification_agent.round_ms3 compact > ~/ms3_compact_${LSB_JOBINDEX:-1}.txt
echo "JOB ms3 ${LSB_JOBINDEX:-1} DONE"
