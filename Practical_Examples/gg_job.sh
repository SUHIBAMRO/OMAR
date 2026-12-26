#!/bin/bash
# gg: round GG (gg_preregistration.json): one Transolver-FiLM for many geometries. One job, all stages (pretrain on
# 350 NB classes x 60 samples, seen / zero-shot evaluation, fine-tune and scratch on 50 held-out classes); resumable
# (checkpoint after every pretraining epoch, one result file per class and stage): a resubmission continues.
# GPU utilisation, memory and power are logged every 10 s to gg_runs/nvidia_smi.csv (round_figures gpu). Exit 3 = no CUDA on this host
# (-Q "EXCLUDE(3)" requeues on another host). MANUAL submission (one line, after Omar's OK):
#   bsub -J gg -gpu "num=1:mode=exclusive_process" -q BatchGPU -Q "EXCLUDE(3)" -R "select[hname!=makalu85] span[hosts=1] rusage[mem=48000]" -n 4 -W 24:00 -o gg.%J.out -e gg.%J.err < gg_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA device'" || { echo "PRECHECK FAILED on $(hostname): CUDA not usable; exit 3 (requeued on another host)"; exit 3; }
python -m omar_pfem.verification_agent.round_gg precheck || { echo "STOP: precheck failed on $(hostname)"; exit 1; }
mkdir -p omar_pfem/verification_agent/gg_runs
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -l 10 >> omar_pfem/verification_agent/gg_runs/nvidia_smi.csv &
SMI=$!
python -u -m omar_pfem.verification_agent.round_gg run --device cuda
rc=$?
kill $SMI
echo "JOB gg DONE rc=$rc host=$(hostname)"
exit $rc
