#!/bin/bash
# z3: round Z3 operator runs (no_zoo3d_preregistration.json): GROUP=a (deeponet deeponet_ff lno) or b (transolver_film
# mgn_t), 3 classes x 2 seeds, 400 epochs, l2h1 loss, the 2D-tuned configurations. Resumable (finished runs are
# skipped). Starts after the data job (-w "done(z3data)"). MANUAL submission (both groups in one line):
#   for g in a b; do GROUP=$g bsub -J z3$g -w "done(z3data)" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu91 makalu94 makalu96" \
#        -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o z3$g.%J.out -e z3$g.%J.err < z3_job.sh; done
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -c "import torch; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
if [ "$GROUP" = "a" ]; then ARCHS="deeponet deeponet_ff lno"; else ARCHS="transolver_film mgn_t"; fi
for s in 0 1; do for c in T1_plate_hole_tension T2_notched_bending T3_two_holes_shear_twist; do for a in $ARCHS; do
  python -u -m omar_pfem.verification_agent.no_zoo3d final $a $c --seed $s --device cuda || echo "FAILED $a $c $s"
done; done; done
python -m omar_pfem.verification_agent.no_zoo3d compact > ~/z3_compact_$GROUP.txt
echo "JOB z3 $GROUP DONE"
