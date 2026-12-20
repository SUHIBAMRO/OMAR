#!/bin/bash
# z3: round Z3 operator runs (no_zoo3d_preregistration.json): array index 1-6 = one class; all 5 architectures and
# both seeds of that class in this job, on the same GPU (400 epochs, l2h1 loss, the 2D-tuned configurations).
# Resumable (finished runs are skipped). Starts after the data job. MANUAL submission (one line):
#   bsub -J "z3[1-6]" -w "done(z3data)" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu91 makalu94 makalu96" \
#        -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o z3.%J.%I.out -e z3.%J.%I.err < z3_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
CLS=(T1_plate_hole_tension C2_cube_spherical_cavity C3_twisted_cuboid C4_hollow_sphere_pressure C5_grooved_shaft C6_L_bracket_bolt)
c=${CLS[$((${LSB_JOBINDEX:-1} - 1))]}
python -c "import torch; print('class $c on', '$(hostname)', 'torch', torch.__version__, torch.cuda.get_device_name(0))"
for s in 0 1; do for a in deeponet deeponet_ff transolver_film lno mgn_t; do
  python -u -m omar_pfem.verification_agent.no_zoo3d final $a $c --seed $s --device cuda || echo "FAILED $a $c $s"
done; done
python -m omar_pfem.verification_agent.no_zoo3d compact > ~/z3_compact_${LSB_JOBINDEX:-1}.txt
echo "JOB z3 $c DONE"
