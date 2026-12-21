#!/bin/bash
# gputime: gpu_timing.py (gpu_timing_preregistration.json): (A) cuDSS vs MKL PARDISO phases on the tangents of the
# 8 hand-made classes at levels 32/64/128; (B) the optimised solver at the reference levels of the 8 hand-made and
# 24 round-NG classes. Resumable. MANUAL submission (one line):
#   bsub -J gputime -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu91 makalu94 makalu96" \
#        -R "span[hosts=1] rusage[mem=64000]" -n 8 -W 12:00 -o gputime.%J.out -e gputime.%J.err < gpu_timing_job.sh
export MKL_NUM_THREADS=8 OMP_NUM_THREADS=8
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -c "import torch; print('gputime on', '$(hostname)', torch.cuda.get_device_name(0))"
python -u -m omar_pfem.verification_agent.gpu_timing claim
python -u -m omar_pfem.verification_agent.gpu_timing reference
python -m omar_pfem.verification_agent.gpu_timing compact > ~/gputime_compact.txt
echo "JOB gputime DONE"
