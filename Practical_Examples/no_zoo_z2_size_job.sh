#!/bin/bash
# no_zoo_z2_size: round Z2 (CRASHTRAL baselines and model sizes; no_zoo2_preregistration.json), group "z2_size" of
# no_zoo.GROUPS. Resumable: every finished run is skipped when the job is submitted again. Prepared for MANUAL
# submission.
#   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" \
#        -n 4 -W 24:00 -o no_zoo_z2_size.%J.out -e no_zoo_z2_size.%J.err < no_zoo_z2_size_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -u -m omar_pfem.verification_agent.no_zoo job z2_size --device cuda
echo "JOB z2_size DONE"
