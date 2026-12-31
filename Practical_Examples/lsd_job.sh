#!/bin/bash
# lsd: round LSD data (lsd_preregistration.json, transfer/LSD_DATA.md). Array index 1..48: 12 chunks of 10 samples per
# body (1-12 T1, 13-24 C2, 25-36 C3, 37-48 C4; round Z3's 20 test + 100 training parameter sets), each sample solved at
# the body's verified level with CPU Newton-AMG (8 threads), checked and stored. A sample is not started if its
# predicted time exceeds what is left of LSD_HOURS, and is skipped if its predicted memory exceeds the plan's limit
# (56 GB for T1, C2, C3; 84 GB for C4; below the rusage of the lines). Resumable: a resubmission computes only what
# is missing. CPU only, no GPU. THREE MANUAL submissions (Omar's OK), same script; lsdf = the first chunk of T1, C2, C3
# (test samples 0-9: the spot checks, lsds_job.sh, wait until it has ended and then read their level n from its files):
#   bsub -J "lsdf[1,13,25]" -q Batch72 -R "select[hname!=makalu83 && hname!=makalu85 && hname!=makalu94 && hname!=makalu95] span[hosts=1] rusage[mem=64000]" -n 8 -W 72:00 -o lsd.%J.%I.out -e lsd.%J.%I.err < lsd_job.sh
#   bsub -J "lsd[2-12,14-24,26-36]" -q Batch72 -R "select[hname!=makalu83 && hname!=makalu85 && hname!=makalu94 && hname!=makalu95] span[hosts=1] rusage[mem=64000]" -n 8 -W 72:00 -o lsd.%J.%I.out -e lsd.%J.%I.err < lsd_job.sh
#   bsub -J "lsd[37-48]" -q Batch72 -R "select[hname!=makalu83 && hname!=makalu85 && hname!=makalu94 && hname!=makalu95] span[hosts=1] rusage[mem=96000]" -n 8 -W 72:00 -o lsd.%J.%I.out -e lsd.%J.%I.err < lsd_job.sh
# A chunk stopped by the time budget (line "BUDGET:") is resubmitted alone with the single-index line it prints.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
unset LSD_TEST LSD_MEM_GB
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export LSD_HOURS=68
python -m omar_pfem.verification_agent.round_lsd precheck 2>&1 | grep -v -i "warn\|torch.jit"
rc=${PIPESTATUS[0]}
[ $rc -ne 0 ] && { echo "STOP: precheck failed on $(hostname) (rc=$rc)"; exit 1; }
python -u -m omar_pfem.verification_agent.round_lsd data ${LSB_JOBINDEX:-1}
rc=$?
echo "JOB lsd ${LSB_JOBINDEX:-1} DONE rc=$rc host=$(hostname)"
exit $rc
