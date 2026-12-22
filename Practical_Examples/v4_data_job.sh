#!/bin/bash
# v4data: round V4 part R data (v4_preregistration.json): array index 1..6 = one manufactured family each
# (MS_B/D/G smooth/steep): training sets at two levels, validation, test at six levels, two OOD sets. 8 workers,
# CPU only, resumable. MANUAL submission (one line):
#   bsub -J "v4data[1-6]" -q Batch72 -R "span[hosts=1] rusage[mem=48000]" -n 8 -W 72:00 -o v4data.%J.%I.out -e v4data.%J.%I.err < v4_data_job.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
C=(MS_B_smooth MS_B_steep MS_D_smooth MS_D_steep MS_G_smooth MS_G_steep)
cls=${C[$((${LSB_JOBINDEX:-1} - 1))]}
echo "v4data $cls on $(hostname)"
python -u -m omar_pfem.verification_agent.round_v4 data $cls --workers 8
echo "JOB v4data ${LSB_JOBINDEX:-1} DONE"
