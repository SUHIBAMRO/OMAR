#!/bin/bash
# lp: round LP (lp_preregistration.json): the robust load path (robust_load_path.py) on the 918 generated classes
# excluded in round NB (array elements 1-184: task index-1 of 184, 4-5 classes each) and on the 20 control classes
# verified in round NB (elements 185-188: control task index-185 of 4, 5 classes each). CPU only; needs gmsh and
# pypardiso. Resumable: a class with lp_runs/<class>.json is skipped. One thread per process (Batch72 counts the CPU
# minutes of all processes: 3 spawned workers + an idle main process on 4 slots). A class that uses up 200 min of
# wall time is recorded as 'timeout' (worst element: 5 x 200 min x 3 workers = 3000 CPU-min < 4320).
# MANUAL submission (one line; no host list; exit code 3 = gmsh/pypardiso not usable here -> LSF requeues elsewhere):
#   bsub -J "lp[1-188]" -q Batch72 -Q "EXCLUDE(3)" -R "select[hname!=makalu85] span[hosts=1] rusage[mem=16000]" -n 4 -W 72:00 -o lp.%J.%I.out -e lp.%J.%I.err < lp_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -c "import gmsh, pypardiso" || { echo "PRECHECK FAILED on $(hostname): gmsh or pypardiso cannot be imported; exit 3 (requeued on another host)"; exit 3; }
i=${LSB_JOBINDEX:?not an array element}
if [ "$i" -le 184 ]; then
  python -u -m omar_pfem.verification_agent.round_lp run --set excluded --task $((i - 1)) --ntasks 184 --workers 3 --budget-min 200
elif [ "$i" -le 188 ]; then
  python -u -m omar_pfem.verification_agent.round_lp run --set control --task $((i - 185)) --ntasks 4 --workers 3 --budget-min 200
else
  echo "FAILED: array index $i outside 1-188"; exit 1
fi
rc=$?
echo "JOB lp[$i] DONE rc=$rc"
exit $rc
