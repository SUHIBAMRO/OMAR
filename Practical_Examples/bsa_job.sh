#!/bin/bash
# bsa: round BSA (bsa_preregistration.json) = round BS unchanged, on A100 GPUs, output bsa_runs/. Index 1-40 as round BS
# (round_bs.task_of). The GPU type is requested as a resource (-R "a100", as in the HPC centre's batch.1gpu), and the
# python code exits 3 if the GPU is not an A100 (requeued elsewhere). Worst measured model in round BS: 3,629 s on
# an H100, at most two models per task -> -W 8:00 (also stops a hung task).
# MANUAL submission (one line; no host names):
#   bsub -J "bsa[1-40]%6" -gpu "num=1:mode=exclusive_process" -q BatchGPU -Q "EXCLUDE(3)" -R "a100 span[hosts=1] rusage[mem=32000]" -n 4 -W 8:00 -o bsa.%J.%I.out -e bsa.%J.%I.err < bsa_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA device'" || { echo "PRECHECK FAILED on $(hostname): CUDA not usable; exit 3 (requeued on another host)"; exit 3; }
python -u -m omar_pfem.verification_agent.round_bsa gpu ${LSB_JOBINDEX:-1} --device cuda
rc=$?
echo "JOB bsa ${LSB_JOBINDEX:-1} DONE rc=$rc"
exit $rc
