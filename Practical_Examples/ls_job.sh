#!/bin/bash
# ls: round LS pilot (ls_pilot_preregistration.json, transfer/LS_PILOT.md). Array index 1..6 = one 3D body each
# (no_zoo3d.CLASSES3D order: T1, C2, C3, C4, C5, C6). Per body: the mesh ladder 4, 6, 8, 12, 16, 24, 32, 48, 64 at the
# large-load corner, CPU Newton-AMG (8 threads) and GPU Newton-cuDSS at every level while the GPU fits, mesh-to-mesh
# differences d(n/2, n); a level is not started if its predicted time exceeds LS_HOURS or its predicted memory
# LS_MEM_GB (below the job's rusage, so LSF never kills it for memory). Resumable: a resubmission continues after the
# last finished level. GPU log: every GPU of the node every 10 s to ls_runs/pilot/nvidia_smi_<index>.csv.
# Exit 3 = no CUDA on this host (-Q "EXCLUDE(3)" requeues on another host). MANUAL submission (one line, Omar's OK):
#   bsub -J "ls[1-6]" -gpu "num=1:mode=exclusive_process" -q BatchGPU -Q "EXCLUDE(3)" -R "select[hname!=makalu85 && hname!=makalu94 && hname!=makalu95] span[hosts=1] rusage[mem=200000]" -n 8 -W 24:00 -o ls.%J.%I.out -e ls.%J.%I.err < ls_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export LS_HOURS=20 LS_MEM_GB=150
python -m omar_pfem.verification_agent.round_ls precheck --device cuda
rc=$?
[ $rc -eq 3 ] && { echo "PRECHECK FAILED on $(hostname): CUDA or GPU solve not usable; exit 3 (requeued on another host)"; exit 3; }
[ $rc -ne 0 ] && { echo "STOP: precheck failed on $(hostname) (rc=$rc)"; exit 1; }
R=omar_pfem/verification_agent/ls_runs/pilot
mkdir -p $R
GPULOG=$R/nvidia_smi_${LSB_JOBINDEX:-1}.csv
echo "# CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-} host=$(hostname) job=${LSB_JOBID:-0}" >> $GPULOG
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -l 10 >> $GPULOG 2>/dev/null &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT
python -u -m omar_pfem.verification_agent.round_ls pilot ${LSB_JOBINDEX:-1} --device cuda
rc=$?
echo "JOB ls ${LSB_JOBINDEX:-1} DONE rc=$rc host=$(hostname)"
exit $rc
