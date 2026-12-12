#!/bin/bash
# revision_mixed_up_L3: FALLBACK, only if an element of job 3676293 (mixedup[2] = sample 7, mixedup[3] = sample 9)
# hit the 24 h limit before finishing level L3 (51,31,62). Re-solves ONLY L3, starting directly with the number of
# increments the sample's L2 needed (sample 7: 16, sample 9: 8), so no time is lost on failing 4-increment attempts.
# Same solver, tolerance, points and output folder as job 3676293; levels L0-L2 are already saved there and are not
# touched (--levels restricted to L3; the script also skips any level whose .npz exists). Pre-registration unchanged:
# omar_pfem/revision_results/mixed_up_preregistration.json. Prepared for MANUAL submission (ONE line, 2 elements):
#   bsub -J "mixedL3[1-2]" -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=200000]" \
#        -n 16 -W 24:00 -o revision_mixed_up_L3.%J.%I.out -e revision_mixed_up_L3.%J.%I.err < revision_mixed_up_L3_job.sh
# If only ONE sample timed out, submit only its element: -J "mixedL3[1]" (sample 7) or -J "mixedL3[2]" (sample 9).
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_mx/Practical_Examples
export OMP_NUM_THREADS=$LSB_DJOB_NUMPROC MKL_NUM_THREADS=$LSB_DJOB_NUMPROC
SAMPLES=(0 7 9)
STEPS=(0 16 8)
S=${SAMPLES[$LSB_JOBINDEX]}
N=${STEPS[$LSB_JOBINDEX]}
echo "MX L3 rerun: sample $S, n_steps $N, host $(hostname), cores $LSB_DJOB_NUMPROC"
python -u -m omar_pfem.revision_mixed_up --run_dir /scratch/gole3157/pfem_run \
    --out_dir /scratch/gole3157/pfem_run/revision_2026_12/mixed_up/s$S --samples $S \
    --levels "51,31,62" --n_steps $N
