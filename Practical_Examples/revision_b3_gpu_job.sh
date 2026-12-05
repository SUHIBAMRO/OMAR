#!/bin/bash
# revision_b3_gpu: evaluations for the revision of CAS-D-26-02380 (Reviewer 4 comments 3 and 7, plan Part D.2) and
# the efficient 2D CPU baseline (plan Part C item 16). No training. Uses the existing checkpoints and reference
# caches in /scratch/gole3157/pfem_run. Prepared for MANUAL submission (no agent submits jobs).
#   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=120000]" \
#        -n 8 -W 24:00 -o revision_b3.%J.out -e revision_b3.%J.err < revision_b3_gpu_job.sh
# Resumable: submitting it again continues where it stopped.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_rev/Practical_Examples
RUN=/scratch/gole3157/pfem_run
OUT=$RUN/revision_2026_12
mkdir -p $OUT
python -c "import torch, scipy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'scipy', scipy.__version__)"
python -c "import jax; print('jax', jax.__version__)" || echo "NOTE: jax missing (needed only for the CPU baseline step)"
python -u -m omar_pfem.revision_b3_eval --run_dir $RUN --out_dir $OUT || echo "STEP FAILED: revision_b3_eval"
python -u -m omar_pfem.revision_b3_figures $OUT || echo "STEP FAILED: figures"
OMP_NUM_THREADS=8 python -u -m omar_pfem.efficient_cpu_fem --n_repeats 5 --out_json $OUT/efficient_cpu_fem.json || echo "STEP FAILED: efficient_cpu_fem"
python -m omar_pfem.revision_compact $OUT $OUT/efficient_cpu_fem.json
