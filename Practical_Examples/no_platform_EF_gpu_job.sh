#!/bin/bash
# no_platform_EF_gpu: neural operators and GPU FEM on platform classes E (plate with a rotated square
# hole) and F (bar with a V-notch), and the GPU FEM of classes B, C, D again with the corrected
# torch-fem (clockwise elements reordered). Prepared for MANUAL submission (no agent submits jobs).
#   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" \
#        -n 4 -W 24:00 -o no_platform_EF.%J.out -e no_platform_EF.%J.err < no_platform_EF_gpu_job.sh
# Pre-registration: omar_pfem/verification_agent/no_platform_EF_preregistration.json
# Output to bring back: the compact summary printed by step 4 of transfer/no_platform_EF_gpu.md
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_ef/Practical_Examples
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
for c in B_nh_cook C_nh_l_bracket D_nh_two_holes; do
  python -u -m omar_pfem.verification_agent.no_platform_models fem_gpu "$c" --device cuda
  python -u -m omar_pfem.verification_agent.no_platform_models summarize "$c"
done
for c in E_nh_square_hole F_nh_notched_bar; do
  python -u -m omar_pfem.verification_agent.no_platform_models fem_gpu "$c" --device cuda
  for a in deeponet fno_masked transolver; do
    for s in 0 1; do
      python -u -m omar_pfem.verification_agent.no_platform_models train "$c" "$a" --seed "$s" --device cuda --epochs 400
    done
  done
  python -u -m omar_pfem.verification_agent.no_platform_models summarize "$c"
done
python -m omar_pfem.verification_agent.no_platform_compact
