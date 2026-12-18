#!/bin/bash
# generated_classes: round M data (point 4 of the 5 Dec programme): pilot (reference mesh), 10 test samples and
# coarse-FEM QoIs of each of the 16 generated classes X001-X016 (CPU work; submitted to BatchGPU only because that
# queue is known to work). Resumable per class. Prepared for MANUAL submission.
#   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" \
#        -n 4 -W 24:00 -o generated_classes.%J.out -e generated_classes.%J.err < generated_classes_job.sh
# Pre-registration: omar_pfem/verification_agent/knowledge_preregistration.json
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
for c in $(python -c "import json;print(' '.join(s['name'] for s in json.load(open('omar_pfem/verification_agent/generated_classes.json'))))"); do
  python -u -m omar_pfem.verification_agent.class_generator generate $c || echo "FAILED $c"
done
tar czf ~/generated_classes_results.tar.gz omar_pfem/verification_agent/no_runs/X0*/qoi_fem_coarse.json omar_pfem/verification_agent/no_runs/X0*/pilot.json omar_pfem/verification_agent/no_runs/X0*/manifest.json
echo "JOB generated_classes DONE"
