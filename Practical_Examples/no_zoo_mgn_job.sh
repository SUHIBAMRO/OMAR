#!/bin/bash
# no_zoo_mgn: round Z of the 5 Dec programme (point 2), architecture group "mgn" of no_zoo.GROUPS:
# HPO (8 trials x 3 classes), finals (8 classes x 2 seeds), and the group's extra runs. Resumable: every
# finished run is skipped when the job is submitted again. Prepared for MANUAL submission.
#   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" \
#        -n 4 -W 24:00 -o no_zoo_mgn.%J.out -e no_zoo_mgn.%J.err < no_zoo_mgn_job.sh
# Pre-registration: omar_pfem/verification_agent/no_zoo_preregistration.json
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -u -m omar_pfem.verification_agent.no_zoo job mgn --device cuda
echo "JOB mgn DONE"
