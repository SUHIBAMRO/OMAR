#!/bin/bash
# ggh: round GGH (ggh_preregistration.json): round GG's pooled Transolver-FiLM (350 NB classes x 60 samples) trained
# with an L2 + H1 loss in every stage. One job: pretraining, seen / zero-shot evaluation, fine-tune and scratch on the 50
# held-out classes, then GG's fine-tuning repeated for the 3 probe classes. Resumable (checkpoint after every
# pretraining epoch, one result file per class and stage): a resubmission continues where it stopped.
# GPU log: every GPU of the node every 10 s to ggh_runs/nvidia_smi.csv; the line before it names the GPU LSF gave the
# job (round_figures marks it). Exit 3 = no CUDA on this host (-Q "EXCLUDE(3)" requeues on another host).
# makalu85 and makalu94 (GPU 2: no CUDA device) are excluded. MANUAL submission (one line, after Omar's OK):
#   bsub -J ggh -gpu "num=1:mode=exclusive_process" -q BatchGPU -Q "EXCLUDE(3)" -R "select[hname!=makalu85 && hname!=makalu94] span[hosts=1] rusage[mem=48000]" -n 4 -W 24:00 -o ggh.%J.out -e ggh.%J.err < ggh_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA device'" || { echo "PRECHECK FAILED on $(hostname): CUDA not usable; exit 3 (requeued on another host)"; exit 3; }
python -m omar_pfem.verification_agent.round_ggh precheck || { echo "STOP: precheck failed on $(hostname)"; exit 1; }
R=omar_pfem/verification_agent/ggh_runs
mkdir -p $R
echo "# CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}" >> $R/nvidia_smi.csv
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -l 10 >> $R/nvidia_smi.csv 2>/dev/null &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT
python -u -m omar_pfem.verification_agent.round_ggh run --device cuda
rc=$?
echo "JOB ggh DONE rc=$rc host=$(hostname)"
exit $rc
