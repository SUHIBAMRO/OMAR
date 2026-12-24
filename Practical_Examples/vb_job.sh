#!/bin/bash
# vb: round VB models (vb_preregistration.json), index 1-36 = family x architecture x seed (round_vb.task_of);
# 4 models with 1,000 samples, and for seeds 1 and 2 the same 4 with 100 samples. Resumable (finished models are
# skipped). Starts after vbdata. MANUAL submission (one line):
# 24 Dec: no host list (HPC centre: do not name hosts). The GPU code needs gmsh (FEM bench / exact-field
# evaluation) and CUDA; the precheck exits with code 3 when either is not usable, and -Q "EXCLUDE(3)" makes LSF
# requeue the task on another host (instead of training with silently failing parts).
#   bsub -J "vb[1-36]%8" -gpu "num=1:mode=exclusive_process" -q BatchGPU -Q "EXCLUDE(3)" -R "span[hosts=1] rusage[mem=64000]" -n 4 -W 24:00 -o vb.%J.%I.out -e vb.%J.%I.err < vb_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -c "import gmsh, torch; assert torch.cuda.is_available(), 'no CUDA device'" || { echo "PRECHECK FAILED on $(hostname): gmsh or CUDA not usable; exit 3 (requeued on another host)"; exit 3; }
python -u -m omar_pfem.verification_agent.round_vb gpu ${LSB_JOBINDEX:-1} --device cuda
rc=$?
echo "JOB vb ${LSB_JOBINDEX:-1} DONE rc=$rc"
exit $rc
