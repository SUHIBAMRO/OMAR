#!/bin/bash
# vbdata: round VB data (vb_preregistration.json): 1,000 new training samples of one manufactured family, solved at
# its two V4 training levels (index 1-6 = round_vb.FAMILIES). Resumable. MANUAL submission (one line):
#   bsub -J "vbdata[1-6]" -q Batch72 -R "span[hosts=1] rusage[mem=32000]" -n 8 -W 24:00 -o vbdata.%J.%I.out -e vbdata.%J.%I.err < vb_data_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
FAM=$(python -c "from omar_pfem.verification_agent.round_vb import FAMILIES; print(FAMILIES[${LSB_JOBINDEX:-1} - 1])")
python -u -m omar_pfem.verification_agent.round_vb data $FAM --workers 8
echo "JOB vbdata ${LSB_JOBINDEX:-1} $FAM DONE"
