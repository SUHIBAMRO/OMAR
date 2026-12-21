#!/bin/bash
# pdata: training (100) and extra test (25) samples for every verified generated class (platform_data.py), 20 classes
# per array task, 4 worker processes, CPU only. Resumable. Check the free disk space first (about 10-20 GB).
# MANUAL submission (one line):
#   bsub -J "pdata[1-48]%30" -w "ended(repilot2)" -q Batch72 -R "span[hosts=1] rusage[mem=24000]" -n 4 -W 72:00 -o pdata.%J.%I.out -e pdata.%J.%I.err < platform_data_job.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -u -m omar_pfem.verification_agent.platform_data block ${LSB_JOBINDEX:-1} --workers 4
echo "JOB pdata ${LSB_JOBINDEX:-1} DONE"
