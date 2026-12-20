#!/bin/bash
# z3data: round Z3 data (no_zoo3d_preregistration.json): 3 parametrized 3D classes, 100 training and 20 test samples
# each (compressible neo-Hookean, P2 tetrahedra, no_zoo3d.LEVEL). CPU only. Resumable per split. MANUAL submission:
#   bsub -J z3data -q Batch24 -R "span[hosts=1] rusage[mem=64000]" -n 8 -W 24:00 -o z3data.%J.out -e z3data.%J.err < z3data_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -c "import gmsh" || { echo "gmsh not importable on $(hostname)"; exit 1; }
for c in T1_plate_hole_tension T2_notched_bending T3_two_holes_shear_twist; do
  python -u -m omar_pfem.verification_agent.no_zoo3d data $c --n_train 100 --n_test 20 --workers 8 || echo "FAILED $c"
done
echo "JOB z3data DONE"
