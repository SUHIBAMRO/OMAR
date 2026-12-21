#!/bin/bash
# msdata: round MS data (ms_preregistration.json), array index 1-32 = one MMS class: 100 training + 20 test samples
# at the reference level, coarse levels 2-8 on the test samples, 4 worker processes, CPU only. Resumable.
# MANUAL submission:
#   bsub -J "msdata[1-32]%16" -q Batch72 -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 72:00 -o msdata.%J.%I.out -e msdata.%J.%I.err < ms_data_job.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
C=$(python -c "import json; print(json.load(open('omar_pfem/verification_agent/ms_preregistration.json'))['classes'][${LSB_JOBINDEX:-1}-1])")
echo "msdata $C on $(hostname)"
python -u -m omar_pfem.verification_agent.round_ms data $C --workers 4
echo "JOB msdata $C DONE"
