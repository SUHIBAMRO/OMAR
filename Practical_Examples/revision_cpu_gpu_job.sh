#!/bin/bash
# revision_cpu_gpu: Professor Rabczuk's point (a) of 11 Dec 2026 -- fastest CPU and fastest GPU finite-element
# implementations on identical problems and meshes. Part A: the six B1/B2 problems at N = 13, 17, 21 (efficient CPU
# one-by-one and in parallel, GPU batched solver bs = 1 and 128). Part B: Section 6.4's B1 problem at N = 401-1401
# (cuDSS assembled-direct on the GPU vs the same algorithm with MKL PARDISO on the CPU). Timing only, no training.
# Pre-registration: omar_pfem/revision_results/cpu_gpu_preregistration.json. Prepared for MANUAL submission.
#   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "a100 span[hosts=1] rusage[mem=120000]" \
#        -n 16 -W 06:00 -o revision_cpu_gpu.%J.out -e revision_cpu_gpu.%J.err < revision_cpu_gpu_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_cg/Practical_Examples
export OMP_NUM_THREADS=$LSB_DJOB_NUMPROC MKL_NUM_THREADS=$LSB_DJOB_NUMPROC
OUT=/scratch/gole3157/pfem_run/revision_2026_12/cpu_gpu
mkdir -p $OUT
python -u -m omar_pfem.revision_cpu_gpu --part B --out_json $OUT/cpu_gpu_B.json
python -u -m omar_pfem.revision_cpu_gpu --part A --out_json $OUT/cpu_gpu_A.json
