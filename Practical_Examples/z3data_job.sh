#!/bin/bash
# z3data: round Z3 data (no_zoo3d_preregistration.json): 6 parametrized 3D classes, 100 training and 20 test samples
# each (compressible neo-Hookean, P2 tetrahedra, no_zoo3d.LEVELS), 8 worker processes. CPU only. Resumable per class
# and split. MANUAL submission:
#   bsub -J z3data3 -q Batch72 -R "span[hosts=1] rusage[mem=64000]" -n 8 -W 72:00 -o z3data3.%J.out -e z3data3.%J.err < z3data_job.sh
# Batch72 (Batch24's limit of 24 CPU-h for the whole job is about 3 h for 8 busy cores); one thread per process
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
echo "z3data on $(hostname)"
python -c "import gmsh" || { echo "gmsh not importable on $(hostname)"; exit 1; }
for c in T1_plate_hole_tension C2_cube_spherical_cavity C3_twisted_cuboid C4_hollow_sphere_pressure C5_grooved_shaft C6_L_bracket_bolt; do
  python -u -m omar_pfem.verification_agent.no_zoo3d data $c --n_train 100 --n_test 20 --workers 8 || echo "FAILED $c"
done
cat omar_pfem/verification_agent/no_runs3d/*/*_manifest.json > ~/z3data_manifests.txt
echo "JOB z3data DONE"
