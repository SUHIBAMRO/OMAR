#!/bin/bash
# generated_m2: round M2 data (knowledge_m2_preregistration.json): 100 new generated classes X017-X116 as a job
# array of 20 x 5 classes (pilot = verified reference mesh, 10 test samples, coarse-FEM QoIs, CPU timing of the
# coarse levels). A pilot that does not converge is recorded (no verified reference) instead of stopping the
# job. Resumable per class. Prepared for MANUAL submission (one command submits all 20):
#   bsub -J "genm2[1-20]" -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" \
#        -n 4 -W 24:00 -o genm2.%J.%I.out -e genm2.%J.%I.err < generated_m2_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
i=${LSB_JOBINDEX:-1}
first=$((17 + 5 * (i - 1)))
last=$((first + 4))
echo "array index $i: classes X$(printf %03d $first)-X$(printf %03d $last)"
python -u -m omar_pfem.verification_agent.class_generator range ${first}-${last}
echo "JOB generated_m2 $i DONE"
