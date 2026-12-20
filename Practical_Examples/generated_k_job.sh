#!/bin/bash
# generated_k: round K data (knowledge_k_preregistration.json): 1000 generated neo-Hookean classes X157-X1156 as a job
# array of 200 x 5 classes on the CPU queue Batch24 (the class generation uses no GPU), same pipeline as round M2:
# pilot, 10 test samples, coarse-FEM QoIs, CPU timing. Resumable per class. Prepared for MANUAL submission; at most
# 60 tasks run at a time (%60) so that the shared queue is not taken over:
#   bsub -J "genk[1-200]%60" -q Batch24 -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 \
#        -o genk.%J.%I.out -e genk.%J.%I.err < generated_k_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
i=${LSB_JOBINDEX:-1}
first=$((157 + 5 * (i - 1)))
last=$((first + 4))
echo "array index $i: classes X$(printf %03d $first)-X$(printf %03d $last) on $(hostname)"
python -c "import gmsh" || { echo "gmsh not importable on $(hostname)"; exit 1; }
python -u -m omar_pfem.verification_agent.class_generator range ${first}-${last}
echo "JOB generated_k $i DONE"
