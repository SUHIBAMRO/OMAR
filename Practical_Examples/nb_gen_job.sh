#!/bin/bash
# nbgen: round NB part A (nb_preregistration.json): the 5,000 new generated neo-Hookean classes X1157-X6156 with the
# pipeline of rounds M2/K (class_generator range: pilot, 10 test samples, coarse FEM with all QoIs, CPU timing).
# Array index i = 1..200 with NBOFF = 0, 200, 400, 600, 800 (the cluster refuses arrays above 200-ish indices;
# 22 Dec: [1-1000] was refused) -> classes X(1157+5(i-1+NBOFF)) .. X(1161+5(i-1+NBOFF)). Queue Batch72 (round K's lesson: Batch24's
# 24 CPU-h job limit killed tasks); one thread per process. Resumable per class. At most 60 tasks at a time.
# MANUAL submission (one line):
#   for o in 0 200 400 600 800; do NBOFF=$o bsub -J "nbgen[1-200]%12" -w "ended(nbdata)" -q Batch72 -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 72:00 -o nbgen.%J.%I.out -e nbgen.%J.%I.err < nb_gen_job.sh; done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
i=${LSB_JOBINDEX:-1}
first=$((1157 + 5 * (i - 1 + ${NBOFF:-0})))
last=$((first + 4))
echo "nbgen $i: classes X$first-X$last on $(hostname)"
python -c "import gmsh" || { echo "gmsh not importable on $(hostname)"; exit 1; }
python -u -m omar_pfem.verification_agent.class_generator range ${first}-${last}
echo "JOB nbgen $i DONE"
