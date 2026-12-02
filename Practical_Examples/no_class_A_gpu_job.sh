#!/bin/bash
# no_class_A_gpu: neural operators (Transolver, DeepONet, FNO on a masked grid) against verified FEM
# on problem class A (step 2 of Professor Rabczuk's reply of 30 Nov). Prepared for MANUAL submission
# (no agent submits jobs).
#   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" \
#        -n 4 -W 12:00 -o no_class_A_gpu.%J.out -e no_class_A_gpu.%J.err < no_class_A_gpu_job.sh
# Pre-registration: omar_pfem/verification_agent/no_assessment_preregistration.json (frozen before
# any data or training). Output to bring back: omar_pfem/verification_agent/cluster_jobs/no_class_A_result.json
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_no/Practical_Examples
python -c "import torch, timm, skfem; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
python -u -m omar_pfem.verification_agent.no_models fem_gpu --device cuda
for a in deeponet fno_masked transolver; do
  for s in 0 1; do
    python -u -m omar_pfem.verification_agent.no_models train "$a" --seed "$s" --device cuda --epochs 400
  done
done
python -u -m omar_pfem.verification_agent.no_models summarize
