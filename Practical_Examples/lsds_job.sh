#!/bin/bash
# lsds: round LSD spot checks (lsd_preregistration.json, transfer/LSD_DATA.md). Array index 1..9 = (T1, C2, C3) x test
# samples 0, 1, 2: the sample at its level n (read from the data file when lsd has stored it, else solved here) and at
# level 2n (CPU Newton-AMG, 8 threads), then d(n, 2n) and an error map. Levels 2n need up to about 130 GB, so the job
# runs where the pilot ran (BatchGPU nodes, 200 GB reserved); the GPU itself is not used. A level 2n is not started if
# its predicted time or memory exceeds LSD_HOURS or 150 GB (checked again with the actual unknowns after its setup).
# Resumable; at most 2 attempts per spot check. MANUAL submission (Omar's OK), after the lsdf line of lsd_job.sh: it
# waits until lsdf (the first chunks of T1, C2, C3, which hold test samples 0-2) has ended:
#   bsub -J "lsds[1-9]" -w "ended(lsdf)" -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "select[hname!=makalu83 && hname!=makalu85 && hname!=makalu94 && hname!=makalu95] span[hosts=1] rusage[mem=200000]" -n 8 -W 24:00 -o lsds.%J.%I.out -e lsds.%J.%I.err < lsds_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
unset LSD_TEST
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export LSD_HOURS=22 LSD_MEM_GB=150
python -m omar_pfem.verification_agent.round_lsd precheck 2>&1 | grep -v -i "warn\|torch.jit"
rc=${PIPESTATUS[0]}
[ $rc -ne 0 ] && { echo "STOP: precheck failed on $(hostname) (rc=$rc)"; exit 1; }
python -u -m omar_pfem.verification_agent.round_lsd spot ${LSB_JOBINDEX:-1}
rc=$?
echo "JOB lsds ${LSB_JOBINDEX:-1} DONE rc=$rc host=$(hostname)"
exit $rc
