#!/bin/bash
# st: round ST (st_preregistration.json): 12 sampled NB classes, first test sample, levels 8-48 and reference 64 with
# the robust load path; errors against level 64 (st_runs/<class>.json). Serial, one thread (the time growth from
# level 8 is part of the score). Resumable: a class with a file is skipped.
# MANUAL submission:
#   bsub -J st -q Batch72 -Q "EXCLUDE(3)" -R "select[hname!=makalu85] span[hosts=1] rusage[mem=16000]" -n 1 -W 72:00 -o st.%J.out -e st.%J.err < st_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -c "import gmsh, pypardiso" || { echo "PRECHECK FAILED on $(hostname): gmsh or pypardiso cannot be imported; exit 3 (requeued on another host)"; exit 3; }
python -u -m omar_pfem.verification_agent.round_st solve --n 12
rc=$?
echo "JOB st DONE rc=$rc"
exit $rc
