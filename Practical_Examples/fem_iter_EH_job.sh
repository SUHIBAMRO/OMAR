#!/bin/bash
# fem_iter_EH: round S (iterative solvers and preconditioners vs direct; fem_iter_preregistration.json), classes:
# E_nh_square_hole F_nh_notched_bar G_nh_stepped_plate H_nh_beam_hole. Resumable (finished solver/level rows are skipped). Prepared for MANUAL submission.
#   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" \
#        -n 4 -W 24:00 -o fem_iter_EH.%J.out -e fem_iter_EH.%J.err < fem_iter_EH_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -c "import pyamg" 2>/dev/null || pip install --no-index ~/OMAR_z/wheels/pyamg-5.2.1-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
python -c "import torch, pyamg; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0), 'pyamg', pyamg.__version__)"
for c in E_nh_square_hole F_nh_notched_bar G_nh_stepped_plate H_nh_beam_hole; do
  python -u -m omar_pfem.verification_agent.fem_iter bench $c --device cuda || echo "FAILED $c"
done
python -m omar_pfem.verification_agent.fem_iter compact > ~/fem_iter_EH_compact.txt
echo "JOB fem_iter_EH DONE"
