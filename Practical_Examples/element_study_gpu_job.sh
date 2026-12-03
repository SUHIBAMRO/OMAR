#!/bin/bash
# element_study_gpu: P1, P2, Q1 with torch-fem (direct) on the GPU and the CPU baseline on the same
# node. Prepared for MANUAL submission (no agent submits jobs).
#   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" \
#        -n 4 -W 12:00 -o element_study_gpu.%J.out -e element_study_gpu.%J.err < element_study_gpu_job.sh
# Pre-registration: omar_pfem/verification_agent/element_study_gpu_preregistration.json
# Output to bring back: omar_pfem/verification_agent/cluster_jobs/element_study_gpu_result.json
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_el/Practical_Examples
python -u -m omar_pfem.verification_agent.element_study run_gpu cuda
