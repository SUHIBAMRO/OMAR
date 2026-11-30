#!/bin/bash
# kinn_fem_gpu: KINN-DEM against GPU FEM, and the assessment of GPU FEM implementations
# (Professor Rabczuk's reply of 30 Nov). Prepared for MANUAL submission (no agent submits jobs).
#   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=64000]" \
#        -n 8 -W 24:00 -o kinn_fem_gpu.%J.out -e kinn_fem_gpu.%J.err < kinn_fem_gpu_job.sh
# Pre-registration: omar_pfem/verification_agent/kinn_vs_fem_preregistration.json (frozen before any GPU run)
# Output to bring back: omar_pfem/verification_agent/cluster_jobs/kinn_fem_result.json
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR/Practical_Examples
python -u -m omar_pfem.verification_agent.kinn_vs_fem env
python -u -m omar_pfem.verification_agent.kinn_vs_fem fem --device cuda
for p in plate_le plate_nh; do
  if [ "$p" = plate_le ]; then m=80; else m=88; fi
  for s in 0 1 2; do
    python -u -m omar_pfem.verification_agent.kinn "$p" --device cuda --adam 5000 --lbfgs 100 --every 100 --seed "$s" --n_mesh "$m"
  done
done
python -u -m omar_pfem.verification_agent.kinn_vs_fem summarize
