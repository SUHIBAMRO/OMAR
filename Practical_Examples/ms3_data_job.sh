#!/bin/bash
# ms3data: round MS3 data (ms3_preregistration.json), array index 1-12 = one 3D MMS class: 100 train + 20 test
# samples at the Z3 level, coarse levels on the test samples, 8 worker processes, CPU only. Resumable.
# MANUAL submission:
#   bsub -J "ms3data[1-12]" -q Batch72 -R "span[hosts=1] rusage[mem=64000]" -n 8 -W 72:00 -o ms3data.%J.%I.out -e ms3data.%J.%I.err < ms3_data_job.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
C=$(python -c "import json; print(json.load(open('omar_pfem/verification_agent/ms3_preregistration.json'))['classes'][${LSB_JOBINDEX:-1}-1])")
echo "ms3data $C on $(hostname)"
python -c "import gmsh" || { echo "gmsh not importable on $(hostname)"; exit 1; }
python -u -m omar_pfem.verification_agent.round_ms3 data $C --workers 8
echo "JOB ms3data $C DONE"
