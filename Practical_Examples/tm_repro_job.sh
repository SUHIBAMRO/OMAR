#!/bin/bash
# tm_repro: round R (reproduction of TensorMesh's batched Poisson-solve claim; tm_repro_preregistration.json).
# Short job (minutes). Prepared for MANUAL submission.
#   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" \
#        -n 4 -W 02:00 -o tm_repro.%J.out -e tm_repro.%J.err < tm_repro_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -c "import torch, tensormesh, torch_sla; print('torch', torch.__version__, torch.cuda.get_device_name(0), 'tensormesh', tensormesh.__version__)"
python -u -m omar_pfem.verification_agent.tm_repro --device cuda
cp omar_pfem/verification_agent/tm_repro_result.json ~/tm_repro_result.json
echo "JOB tm_repro DONE"
