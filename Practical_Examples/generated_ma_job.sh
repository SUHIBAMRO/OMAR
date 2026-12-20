#!/bin/bash
# generated_ma: round MA data (knowledge_ma_preregistration.json): 40 Mooney-Rivlin / Arruda-Boyce classes X117-X156
# as a job array of 20 x 2 classes (pilot = verified reference mesh, 10 test samples, coarse-FEM QoIs, CPU timing),
# then materials_effect (samples 0 and 1 re-solved with neo-Hookean on the same mesh). 2 classes per task because
# Arruda-Boyce solves take about 4x as long as neo-Hookean and 5-class tasks of round M2 reached the 24 h limit.
# Resumable per class. Prepared for MANUAL submission (one command submits all 20; nodes with gmsh's libGLU):
#   bsub -J "genma[1-20]" -m "makalu85 makalu91 makalu94 makalu96" -gpu "num=1:mode=exclusive_process" -q BatchGPU \
#        -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o genma.%J.%I.out -e genma.%J.%I.err < generated_ma_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
i=${LSB_JOBINDEX:-1}
first=$((117 + 2 * (i - 1)))
last=$((first + 1))
echo "array index $i: classes X$(printf %03d $first)-X$(printf %03d $last) on $(hostname)"
python -c "import gmsh" || { echo "gmsh not importable on $(hostname)"; exit 1; }
python -u -m omar_pfem.verification_agent.class_generator range ${first}-${last}
python -u -m omar_pfem.verification_agent.materials_effect ${first}-${last}
echo "JOB generated_ma $i DONE"
