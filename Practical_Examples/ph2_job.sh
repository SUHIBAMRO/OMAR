#!/bin/bash
# ph2: round PH2 (ph2_preregistration.json): index 1-12 = class x seed (round_ph2.task_of); per task 2 architectures x
# 5 modes (l2, l2h1, physics, physics_adm, l2h1_adm). Resumable (finished runs are skipped). Needs gmsh (stored-mesh
# discretisations via geometry2d) and CUDA; the precheck exits 3 when either is unusable -> LSF requeues elsewhere.
# Worst measured run in round PH: 1,245 s (incl. setup) -> about 2 h per task; -W 8:00.
# MANUAL submission (one line; no host names):
#   bsub -J "ph2[1-12]%6" -gpu "num=1:mode=exclusive_process" -q BatchGPU -Q "EXCLUDE(3)" -R "span[hosts=1] rusage[mem=48000]" -n 4 -W 8:00 -o ph2.%J.%I.out -e ph2.%J.%I.err < ph2_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -c "import gmsh, torch; assert torch.cuda.is_available(), 'no CUDA device'" || { echo "PRECHECK FAILED on $(hostname): gmsh or CUDA not usable; exit 3 (requeued on another host)"; exit 3; }
python -u -m omar_pfem.verification_agent.round_ph2 gpu ${LSB_JOBINDEX:-1} --device cuda
rc=$?
echo "JOB ph2 ${LSB_JOBINDEX:-1} DONE rc=$rc"
exit $rc
