#!/bin/bash
# no_platform_GH_gpu: neural operators and GPU FEM on platform classes G (stepped plate) and H
# (cantilever with a hole under end shear). Prepared for MANUAL submission (no agent submits jobs).
#   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" \
#        -n 4 -W 24:00 -o no_platform_GH.%J.out -e no_platform_GH.%J.err < no_platform_GH_gpu_job.sh
# Pre-registrations: omar_pfem/verification_agent/no_platform_GH_preregistration.json and
#                    omar_pfem/verification_agent/method_choice_GH_predictions.json
# Output to bring back: the compact summary printed at the end (step 4 of transfer/no_platform_GH_gpu.md)
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_gh/Practical_Examples
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
for c in G_nh_stepped_plate H_nh_beam_hole; do
  python -u -m omar_pfem.verification_agent.no_platform_models fem_gpu "$c" --device cuda
  for a in deeponet fno_masked transolver; do
    for s in 0 1; do
      python -u -m omar_pfem.verification_agent.no_platform_models train "$c" "$a" --seed "$s" --device cuda --epochs 400
    done
  done
  python -u -m omar_pfem.verification_agent.no_platform_models summarize "$c"
done
python -m omar_pfem.verification_agent.no_platform_compact
