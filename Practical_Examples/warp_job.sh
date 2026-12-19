#!/bin/bash
# warp: round W (NVIDIA Warp warp.fem 1.6.2 against fem_fast/cuDSS; warp_preregistration.json), all 8 platform classes,
# levels 2-64, 3 samples each. Resumable (finished class/level rows are skipped). Prepared for MANUAL submission.
#   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" \
#        -n 4 -W 24:00 -o warp.%J.out -e warp.%J.err < warp_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -c "import warp" 2>/dev/null || pip install --no-index --no-deps ~/warp_lang-1.6.2-py3-none-manylinux2014_x86_64.whl
python -c "import torch, warp as wp; wp.init(); print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0), 'warp', wp.__version__)"
for c in class_A B_nh_cook C_nh_l_bracket D_nh_two_holes E_nh_square_hole F_nh_notched_bar G_nh_stepped_plate H_nh_beam_hole; do
  python -u -m omar_pfem.verification_agent.warp_fem bench $c --device cuda || echo "FAILED $c"
done
python -m omar_pfem.verification_agent.warp_fem compact > ~/warp_compact.txt
echo "JOB warp DONE"
