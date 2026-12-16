#!/bin/bash
# kinn_accel: round K of the 5 Dec programme (point 1), accelerating KINN: 17 settings x 2 problems x 2 seeds,
# 600 s of training each (about 11.5 h). Resumable. Prepared for MANUAL submission.
#   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" \
#        -n 4 -W 24:00 -o kinn_accel.%J.out -e kinn_accel.%J.err < kinn_accel_job.sh
# Pre-registration: omar_pfem/verification_agent/kinn_accel_preregistration.json
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -u -m omar_pfem.verification_agent.kinn_accel job --device cuda
# FEM on the same node, for the comparison K6 (same-node rule)
python -u -m omar_pfem.verification_agent.kinn_vs_fem fem --device cuda --levels 2 4 8 16 32
echo "JOB kinn_accel DONE"
