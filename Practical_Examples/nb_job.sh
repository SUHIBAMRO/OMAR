#!/bin/bash
# nb: round NB part C on the GPU (nb_preregistration.json): array index 1..200, two classes each. Per class, on the
# same GPU node: the optimised FEM bench (round_ng.bench), then deeponet with 100/250/500/1000 training samples and,
# for the classes of its list, transolver_film with 100/1000 (round-NG recipe: round-Z configurations, l2h1,
# 400 epochs, seed 0). Resumable (finished results are skipped). Starts after nbdata. MANUAL submission (one line):
# 24 Dec: no host list (HPC centre: do not name hosts). The GPU code needs gmsh (FEM bench / exact-field
# evaluation) and CUDA; the precheck exits with code 3 when either is not usable, and -Q "EXCLUDE(3)" makes LSF
# requeue the task on another host (instead of training with silently failing parts).
#   bsub -J "nb[1-200]%8" -gpu "num=1:mode=exclusive_process" -q BatchGPU -Q "EXCLUDE(3)" -R "span[hosts=1] rusage[mem=48000]" -n 4 -W 24:00 -o nb.%J.%I.out -e nb.%J.%I.err < nb_job.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_z/Practical_Examples
python -c "import gmsh, torch; assert torch.cuda.is_available(), 'no CUDA device'" || { echo "PRECHECK FAILED on $(hostname): gmsh or CUDA not usable; exit 3 (requeued on another host)"; exit 3; }
python -u -m omar_pfem.verification_agent.round_nb gpu ${LSB_JOBINDEX:-1} --device cuda
rc=$?
echo "JOB nb ${LSB_JOBINDEX:-1} DONE rc=$rc"
exit $rc
