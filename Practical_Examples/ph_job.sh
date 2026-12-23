#!/bin/bash
# ph: round PH (phys_preregistration.json): learning baselines on the same backbone, index 1-4 = classes B, D, F, G
# (deeponet and transolver_film x l2, l2h1, physics, hybrid). Resumable. MANUAL submission (one line):
#   bsub -J "ph[1-4]" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu87 makalu91 makalu94 makalu96" -R "span[hosts=1] rusage[mem=48000]" -n 4 -W 24:00 -o ph.%J.%I.out -e ph.%J.%I.err < ph_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -u -m omar_pfem.verification_agent.round_phys gpu ${LSB_JOBINDEX:-1} --device cuda
echo "JOB ph ${LSB_JOBINDEX:-1} DONE"
