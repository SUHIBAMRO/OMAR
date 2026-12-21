#!/bin/bash
# repilot: classes whose pilot ended with "refinement criterion not met" are generated again with the solver fix
# of 21 Dec (non-converged load steps are no longer accepted). Array index -> class range:
#   1: X017-X116 (round M2: X090)   2-5: X117-X156 in blocks of 10 (round MA: the Mooney-Rivlin classes)
# CPU queue. Resumable per class. MANUAL submission (one line):
#   bsub -J "repilot[1-5]" -q Batch24 -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o repilot.%J.%I.out -e repilot.%J.%I.err < repilot_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
R=(17-116 117-126 127-136 137-146 147-156)
r=${R[$((${LSB_JOBINDEX:-1} - 1))]}
echo "repilot $r on $(hostname)"
python -c "import gmsh" || { echo "gmsh not importable on $(hostname)"; exit 1; }
python -u -m omar_pfem.verification_agent.repilot $r
echo "JOB repilot $r DONE"
