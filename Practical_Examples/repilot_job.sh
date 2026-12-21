#!/bin/bash
# repilot: classes whose pilot ended with "refinement criterion not met", classes without any data and interrupted
# generations are (re)generated with the solver fix of 21 Dec. Array index i -> classes X(17+20(i-1)) ..
# X(36+20(i-1)), i = 1..57 covers X017-X1156; a block with nothing to do ends at once.
# Queue Batch72: Batch24's CPU limit (24 CPU-h for the whole job, all cores) killed round-K tasks (TERM_CPULIMIT).
# One thread per process (3 spawned workers + the main process on 4 slots). Resumable. MANUAL submission:
#   bsub -J "repilot2[1-57]%30" -q Batch72 -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 72:00 -o repilot2.%J.%I.out -e repilot2.%J.%I.err < repilot_job.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
i=${LSB_JOBINDEX:-1}
first=$((17 + 20 * (i - 1)))
last=$((first + 19)); [ $last -gt 1156 ] && last=1156
echo "repilot X$first-X$last on $(hostname)"
python -c "import gmsh" || { echo "gmsh not importable on $(hostname)"; exit 1; }
python -u -m omar_pfem.verification_agent.repilot ${first}-${last}
echo "JOB repilot $first-$last DONE"
