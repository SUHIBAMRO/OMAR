#!/bin/bash
# revision_pidd: Professor Rabczuk, 14 Dec 2026 -- PINO vs. DDNO vs. FEM, six plane cases, all QoIs, against one
# N=201 reference per sample (pre-registration: omar_pfem/revision_results/pidd_preregistration.md).
# One array element per case: (1) identify the uploaded datasets by content, (2) train DDNO with two recipes on the
# PINO's own dataset (selection on samples 850-999 only), (3) score FEM(N=21), PINO and both DDNO on samples 800-849.
# Needs: ~/OMAR_pidd/inputs/PI_<case>.pt (in the bundle) and the six datasets in ~/OMAR_pidd/inputs/npz/ (any names).
# Aborts unless the GPU is an A100. Resumable: finished DD trainings and evaluations are skipped. ~2-3 h per case.
# Prepared for MANUAL submission (one line):
#   bsub -J "pidd[1-6]" -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "a100 span[hosts=1] rusage[mem=32000]" \
#        -n 8 -W 08:00 -o revision_pidd.%J.%I.out -e revision_pidd.%J.%I.err < revision_pidd_job.sh
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_pidd/Practical_Examples

CASES=(B1:neo_hookean B1:mooney_rivlin B1:arruda_boyce B2:neo_hookean B2:mooney_rivlin B2:arruda_boyce)
IDX=${LSB_JOBINDEX:-1}
CASE=${CASES[$((IDX-1))]}
G=${CASE%%:*}; M=${CASE##*:}
IN=~/OMAR_pidd/inputs
W=/scratch/gole3157/pfem_run/revision_2026_12/pidd/${G}_${M}
mkdir -p "$W"
echo "=== case $G x $M (array index $IDX), host $(hostname), $(date) ==="

GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "GPU: $GPU"
case "$GPU" in *A100*) ;; *) echo "ABORT: GPU is not an A100"; exit 1;; esac

echo "=== 1. identify datasets by content ==="
python -u -m omar_pfem.revision_pidd_identify --in_dir "$IN/npz" --out_dir "$W/identify"
DATA="$W/identify/data_${G}_${M}.npz"
PI="$IN/PI_${G}_${M}.pt"
test -f "$DATA" && test -f "$PI"
NTOT=$(python -c "import numpy as np; print(len(np.load('$DATA', allow_pickle=True)['coord']))")
NSEL=$(( NTOT - 800 )); if [ $NSEL -gt 200 ]; then NSEL=200; fi
echo "dataset: $NTOT samples -> DD selection on indices 850..$(( 800 + NSEL - 1 ))"
if [ $NSEL -lt 100 ]; then echo "ABORT: fewer than 100 held-out samples"; exit 1; fi

for R in adam adamw; do
  OPT=1; [ "$R" = adamw ] && OPT=0
  OUT="$W/dd_$R"
  if [ -f "$OUT/data_driven_${G}_${M}.json" ]; then echo "[dd_$R] done, skipping"; continue; fi
  echo "=== 2. train DDNO ($R) ==="
  python -u -m omar_pfem.train_data_driven --geometry "$G" --material "$M" --path "$DATA" --out_dir "$OUT" \
      --ntrain 800 --ntest "$NSEL" --select_skip 50 --opt_steps 75000 --match_pi_optimizer $OPT --seed 0
done

echo "=== 3. evaluate FEM / PINO / DDNO against the N=201 reference ==="
if [ ! -f "$W/qoi_${G}_${M}.json" ]; then
  python -u -m omar_pfem.revision_pi_dd_fem_qoi --geometry "$G" --material "$M" --data_path "$DATA" \
      --pi_ckpt "$PI" --dd_ckpt adam="$W/dd_adam/model_best.pt" --dd_ckpt adamw="$W/dd_adamw/model_best.pt" \
      --ntrain 800 --ntest 50 --N 21 --fine_N 201 --check_N 101 --n_check 5 \
      --point5_json "omar_pfem/point5_results/physical_quantities_${G}_${M}.json" \
      --out_json "$W/qoi_${G}_${M}.json"
fi
python -m omar_pfem.revision_pidd_compact --root /scratch/gole3157/pfem_run/revision_2026_12/pidd
echo "=== done $(date) ==="
