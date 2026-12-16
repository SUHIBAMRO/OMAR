#!/bin/bash
# fem_fast: round F of the 5 Dec programme (point 3): the optimised P2 solver (CPU and GPU, batched) against
# scikit-fem, torch-fem and TensorMesh on the 25 test samples of the eight classes, levels 2-8. Resumable.
# Prepared for MANUAL submission.
#   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" \
#        -n 4 -W 24:00 -o fem_fast_v2.%J.out -e fem_fast_v2.%J.err < fem_fast_v2_job.sh
# Pre-registration: omar_pfem/verification_agent/fem_fast_preregistration.json
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -u -m omar_pfem.verification_agent.fem_fast job --device cuda
echo "JOB fem_fast_v2 DONE"
