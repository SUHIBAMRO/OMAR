#!/bin/bash
# ng: round NG on the GPU (ng_preregistration.json): array index 1-6, four classes each (classes i, i+6, i+12, i+18
# of the frozen list). Per class, on the same GPU: the optimised FEM bench (levels 2-8, CPU PARDISO and cuDSS batch
# 1/5/10), then deeponet and transolver_film (l2h1, 400 epochs, seeds 0 and 1) with full QoIs. Resumable (finished
# results are skipped). Starts after the data job. MANUAL submission (one line):
#   bsub -J "ng[1-6]" -w "done(ngdata)" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu91 makalu94 makalu96" \
#        -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o ng.%J.%I.out -e ng.%J.%I.err < ng_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -u -m omar_pfem.verification_agent.round_ng gpu ${LSB_JOBINDEX:-1} --device cuda
python -m omar_pfem.verification_agent.round_ng compact > ~/ng_compact_${LSB_JOBINDEX:-1}.txt
echo "JOB ng ${LSB_JOBINDEX:-1} DONE"
