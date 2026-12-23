# Round BS: training batch-size sensitivity at an equal optimisation budget (V4 item 10, Sec. 7.3)

Pre-registered in `bs_preregistration.json` (5 hypotheses, frozen 23 Dec 21:41 UTC, before any training).
Only new files: `round_bs.py`, `bs_preregistration.json`, `bs_job.sh`. No existing module used by the running jobs
is changed. It reads the stored data of classes G and E (`no_runs/G_nh_stepped_plate`, `no_runs/E_nh_square_hole`).

Design: classes G (3,290 unknowns) and E (27,924), first 96 training samples (E has 98 stored) and the 25 test
samples; DeepONet and Transolver-FiLM, loss l2h1, batches 1, 2, 4, 8, 16, seeds 0 and 1; budget "steps" = the
default configuration's optimiser steps (9,600 DeepONet, 38,400 FiLM), budget "samples" = 400 epochs. Records test
L2/H1, training time, steps, processed samples, peak GPU memory in training; out of memory is recorded as a result.

| Job | What | Queue | Estimate |
|-----|------|-------|----------|
| bs[1-40]%8 | class x architecture x seed x batch, both budgets | BatchGPU, 32 GB | worst case about 50 GPU-h in all (if GPU batching gave no speed-up), likely 15-25; worst task about 7.5 h |

Steps:
1. Download `round_BS.tar.gz` and check its md5 (value in the chat); download the new `go.sh` (md5 in the chat).
2. `scp -O $HOME\Downloads\round_BS.tar.gz $HOME\Downloads\go.sh gole3157@cslogin.tu-ilmenau.de:~/`
3. `ssh gole3157@cslogin.tu-ilmenau.de "cd ~/OMAR_z && tar xzf ~/round_BS.tar.gz && md5sum Practical_Examples/omar_pfem/verification_agent/round_bs.py"`
4. Read-only pre-check, must print `ALL PRESENT, budgets exact`:
   `ssh gole3157@cslogin.tu-ilmenau.de "cd ~/OMAR_z/Practical_Examples && ~/miniconda3/envs/omar/bin/python -m omar_pfem.verification_agent.round_bs precheck"`
5. After Omar's OK, on the cluster in `~/OMAR_z/Practical_Examples`:
   `bsub -J "bs[1-40]%8" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu91 makalu94 makalu96" -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o bs.%J.%I.out -e bs.%J.%I.err < bs_job.sh`
6. Status: `bash ~/go.sh status` (line bs). Results: `bash ~/go.sh fetch` (includes bs_runs).
