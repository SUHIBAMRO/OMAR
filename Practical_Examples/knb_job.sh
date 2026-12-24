#!/bin/bash
# knb: round NB, memory part (nb_preregistration.json): knowledge build on every class with data, then
# knowledge.experiment_m2(first_new=1157, last=6156, out_name='knowledge_experiment_nb.json') via round_knb (features
# in parallel and cached in knb_features.json, the build and the experiment unchanged). CPU only; needs gmsh.
# Resumable: the feature cache is kept; a finished experiment is not repeated. Measured: 0.36-0.52 s per class with
# 50-160 classes held -> about 4-20 h for 4,082 classes with up to 5,000 held, hence Batch72.
# MANUAL submission (one line; no host list; exit code 3 = gmsh not usable on this host -> LSF requeues elsewhere):
#   bsub -J knb -q Batch72 -Q "EXCLUDE(3)" -R "span[hosts=1] rusage[mem=16000]" -n 8 -W 72:00 -o knb.%J.out -e knb.%J.err < knb_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -c "import gmsh" || { echo "PRECHECK FAILED on $(hostname): gmsh cannot be imported; exit 3 (requeued on another host)"; exit 3; }
python -u -m omar_pfem.verification_agent.round_knb run --workers ${LSB_DJOB_NUMPROC:-8}
rc=$?
echo "JOB knb DONE rc=$rc"
exit $rc
