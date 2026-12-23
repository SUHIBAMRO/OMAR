#!/bin/bash
# bs: round BS (bs_preregistration.json): training batch-size sensitivity at an equal optimisation budget, index 1-40 =
# class x architecture x seed x batch (round_bs.task_of); both budgets of one batch per task. Resumable.
# MANUAL submission (one line):
#   bsub -J "bs[1-40]%8" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu87 makalu91 makalu94 makalu96" -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o bs.%J.%I.out -e bs.%J.%I.err < bs_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -u -m omar_pfem.verification_agent.round_bs gpu ${LSB_JOBINDEX:-1} --device cuda
echo "JOB bs ${LSB_JOBINDEX:-1} DONE"
