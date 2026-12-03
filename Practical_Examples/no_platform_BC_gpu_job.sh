#!/bin/bash
# no_platform_BC_gpu: neural operators and GPU FEM on platform classes B (Cook-type panel) and C
# (L-bracket). Prepared for MANUAL submission (no agent submits jobs).
#   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" \
#        -n 4 -W 24:00 -o no_platform_BC.%J.out -e no_platform_BC.%J.err < no_platform_BC_gpu_job.sh
# Pre-registration: omar_pfem/verification_agent/no_platform_BC_preregistration.json
# Output to bring back: omar_pfem/verification_agent/cluster_jobs/no_<class>_result.json (two files)
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_bc/Practical_Examples
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
for c in C_nh_l_bracket B_nh_cook; do
  python -u -m omar_pfem.verification_agent.no_platform_models fem_gpu "$c" --device cuda
  for a in deeponet fno_masked transolver; do
    for s in 0 1; do
      python -u -m omar_pfem.verification_agent.no_platform_models train "$c" "$a" --seed "$s" --device cuda --epochs 400
    done
  done
  python -u -m omar_pfem.verification_agent.no_platform_models summarize "$c"
done
