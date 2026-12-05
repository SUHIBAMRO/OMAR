#!/bin/bash
# revision_ab_ps_B2: B2 x Arruda-Boyce with the PLANE-STRAIN reduction of the 3D model (material key
# arruda_boyce_ps), for the revision of CAS-D-26-02380 (Reviewer 4 comment 5, question 3 of the revision plan).
# Same data generator (1,000 samples, N = 21, same random fields), same training protocol as the paper
# (800 train / 200 test, batch 8, up to 2000 epochs, validation and checkpoint every 25 epochs, early stopping
# patience 8, min delta 1e-4). Only the energy density differs. Prepared for MANUAL submission.
#   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" \
#        -n 8 -W 24:00 -o revision_ab_ps_B2.%J.out -e revision_ab_ps_B2.%J.err < revision_ab_ps_B2_job.sh
# Resumable: data generation skips finished samples and training resumes from its last checkpoint, so if the
# 24 h limit is reached, submit the same command again.
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate omar
cd ~/OMAR_rev/Practical_Examples
R=/scratch/gole3157/pfem_run/ab_ps
mkdir -p $R
python -c "import torch, jax; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'jax', jax.__version__)"
NPZ=$R/npz_B2/hyperelastic_training_data_q4.npz
if [ ! -f $NPZ ]; then
  python -u -m omar_pfem.data.data_generate_B2 --num_index 1 --num_samples 1000 --Ntheta 21 --Nr 21 --material arruda_boyce_ps --n_workers 8 --out_dir $R/fem_B2
  python -u -m omar_pfem.data.convert_B2_quad --h5_dir $R/fem_B2 --out_dir $R/npz_B2
fi
python -u -m omar_pfem.train_B2 --path $NPZ --material arruda_boyce_ps --ntrain 800 --ntest 200 --epochs 2000 \
  --batch_size 8 --validate_every 25 --save_every 25 --early_stop_patience 8 --early_stop_min_delta 1e-4 \
  --print_every 999999 --out_dir $R/B2_arruda_boyce_ps
python -m omar_pfem.revision_compact $R/B2_arruda_boyce_ps
