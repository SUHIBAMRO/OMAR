#!/bin/bash
# nb: round NB part C on the GPU (nb_preregistration.json): array index 1..200, two classes each. Per class, on the
# same GPU node: the optimised FEM bench (round_ng.bench), then deeponet with 100/250/500/1000 training samples and,
# for the classes of its list, transolver_film with 100/1000 (round-NG recipe: round-Z configurations, l2h1,
# 400 epochs, seed 0). Resumable (finished results are skipped). Starts after nbdata. MANUAL submission (one line):
#   bsub -J "nb[1-200]%8" -w "ended(nbdata)" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu87 makalu91 makalu94 makalu96" -R "span[hosts=1] rusage[mem=48000]" -n 4 -W 24:00 -o nb.%J.%I.out -e nb.%J.%I.err < nb_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -u -m omar_pfem.verification_agent.round_nb gpu ${LSB_JOBINDEX:-1} --device cuda
echo "JOB nb ${LSB_JOBINDEX:-1} DONE"
