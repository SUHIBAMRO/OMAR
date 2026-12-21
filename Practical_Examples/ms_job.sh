#!/bin/bash
# ms: round MS operators (ms_preregistration.json): array index 1-6, five or six of the 32 MMS classes each; deeponet and
# transolver_film (l2h1, 400 epochs, seeds 0 and 1), errors against the exact field and the reference FEM.
# Resumable. Starts after the data job. MANUAL submission (one line):
#   bsub -J "ms[1-6]" -w "ended(msdata)" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu91 makalu94 makalu96" \
#        -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o ms.%J.%I.out -e ms.%J.%I.err < ms_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -u -m omar_pfem.verification_agent.round_ms gpu ${LSB_JOBINDEX:-1} --device cuda
python -m omar_pfem.verification_agent.round_ms compact > ~/ms_compact_${LSB_JOBINDEX:-1}.txt
echo "JOB ms ${LSB_JOBINDEX:-1} DONE"
