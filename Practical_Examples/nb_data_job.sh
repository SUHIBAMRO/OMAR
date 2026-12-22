#!/bin/bash
# nbdata: round NB part B (nb_preregistration.json): 1,000 training (seed 0) and 200 test samples (seed 3) for the
# 400 classes of the deeponet list, 2 classes per array task (1..200), 4 worker processes, CPU only. Resumable per
# class and split. About 75 GB in all. MANUAL submission (one line):
#   bsub -J "nbdata[1-200]%40" -q Batch72 -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 72:00 -o nbdata.%J.%I.out -e nbdata.%J.%I.err < nb_data_job.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -u -m omar_pfem.verification_agent.round_nb data ${LSB_JOBINDEX:-1} --workers 4
echo "JOB nbdata ${LSB_JOBINDEX:-1} DONE"
