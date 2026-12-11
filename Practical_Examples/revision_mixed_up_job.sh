#!/bin/bash
# revision_mixed_up: Professor Rabczuk's point (c) of 11 Dec 2026 -- mixed displacement-pressure (Taylor-Hood P2/P1)
# reference for B3 at four levels, held-out samples 2, 7, 9 (one sample per array element), stress at the shoulder
# check's common points. CPU work (MKL PARDISO); no training. Pre-registration:
# omar_pfem/revision_results/mixed_up_preregistration.json. Prepared for MANUAL submission (ONE line, 3 elements):
#   bsub -J "mixedup[1-3]" -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=200000]" \
#        -n 16 -W 24:00 -o revision_mixed_up.%J.%I.out -e revision_mixed_up.%J.%I.err < revision_mixed_up_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_mx/Practical_Examples
export OMP_NUM_THREADS=$LSB_DJOB_NUMPROC MKL_NUM_THREADS=$LSB_DJOB_NUMPROC
SAMPLES=(0 2 7 9)
S=${SAMPLES[$LSB_JOBINDEX]}
python -u -m omar_pfem.revision_mixed_up --run_dir /scratch/gole3157/pfem_run \
    --out_dir /scratch/gole3157/pfem_run/revision_2026_12/mixed_up/s$S --samples $S
