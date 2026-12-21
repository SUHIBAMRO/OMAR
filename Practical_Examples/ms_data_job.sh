#!/bin/bash
# msdata: round MS data (ms_preregistration.json): 24 manufactured-solution classes (12 bases x smooth/steep), 100
# training + 20 test samples at the reference level, coarse levels 2-8 on the test samples, 8 worker processes,
# CPU only. Resumable per class and split. MANUAL submission:
#   bsub -J msdata -q Batch72 -R "span[hosts=1] rusage[mem=48000]" -n 8 -W 72:00 -o msdata.%J.out -e msdata.%J.err < ms_data_job.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
echo "msdata on $(hostname)"
python -u -m omar_pfem.verification_agent.round_ms data all --workers 8
python -m omar_pfem.verification_agent.round_ms compact > ~/msdata_compact.txt
echo "JOB msdata DONE"
