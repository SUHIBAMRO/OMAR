#!/bin/bash
# ngdata: round NG data (ng_preregistration.json): 100 training samples for each of the 24 sampled generated classes
# (the 10 stored test samples are reused), 8 worker processes, CPU only. Resumable per class. MANUAL submission:
#   bsub -J ngdata -q Batch72 -R "span[hosts=1] rusage[mem=48000]" -n 8 -W 72:00 -o ngdata.%J.out -e ngdata.%J.err < ng_data_job.sh
# Batch72 (Batch24's 24 CPU-h limit covers the whole job); one thread per process
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
echo "ngdata on $(hostname)"
python -u -m omar_pfem.verification_agent.round_ng data all --workers 8
python -m omar_pfem.verification_agent.round_ng compact > ~/ngdata_compact.txt
echo "JOB ngdata DONE"
