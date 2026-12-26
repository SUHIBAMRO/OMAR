#!/bin/bash
# lp: round LP (lp_preregistration.json): the robust load path (robust_load_path.py) on the 918 generated classes
# excluded in round NB (array elements 1-40: task index-1 of 40, about 23 classes each) and on 20 control classes
# verified in round NB (element 41). CPU only; needs gmsh and pypardiso. Resumable: a class with lp_runs/<class>.json
# is skipped. One thread per process (Batch72 counts CPU minutes of all cores: 3 spawned workers + main on 4 slots).
# MANUAL submission (one line; no host list; exit code 3 = gmsh/pypardiso not usable here -> LSF requeues elsewhere):
#   bsub -J "lp[1-41]" -q Batch72 -Q "EXCLUDE(3)" -R "span[hosts=1] rusage[mem=16000]" -n 4 -W 72:00 -o lp.%J.%I.out -e lp.%J.%I.err < lp_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -c "import gmsh, pypardiso" || { echo "PRECHECK FAILED on $(hostname): gmsh or pypardiso cannot be imported; exit 3 (requeued on another host)"; exit 3; }
i=${LSB_JOBINDEX:?not an array element}
if [ "$i" -le 40 ]; then
  python -u -m omar_pfem.verification_agent.round_lp run --set excluded --task $((i - 1)) --ntasks 40 --workers 3
else
  python -u -m omar_pfem.verification_agent.round_lp run --set control --task 0 --ntasks 1 --workers 3
fi
rc=$?
echo "JOB lp[$i] DONE rc=$rc"
exit $rc
