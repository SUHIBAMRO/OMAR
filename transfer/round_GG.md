# Round GG: one neural operator for many geometries (GPU, one job)

Pre-registered in `gg_preregistration.json` (5 hypotheses, frozen 26 Dec 21:44 UTC, before any GPU run; amended
21:50 UTC before any run: only the format of the nvidia-smi log).
New files only: `round_gg.py`, `gg_preregistration.json`, `gg_job.sh`, plus a new `go.sh` (adds `gg` to `status` and
`gg_runs` to `fetch`). No module used by the running jobs (NB, LP, VB, BSA) is changed or shipped.
GG reads the round-NB data already on the cluster: `no_runs/<class>/train1000.npz` and `test200.npz` of the 400 NB
classes.

Design (details in the `round_gg.py` docstring):
- ONE Transolver-FiLM, with the same size as the NB recipe, is trained on 350 NB classes at once, using the first
  60 samples of each (21,000 samples, 30 epochs, batch 8).
- The inputs are class-agnostic: coordinates scaled by the domain size, support and load flags, and six global
  numbers (Poisson ratio, load/E, load direction, aspect ratio). The target is u / (|t| L / E).
- Evaluation, on the 200 test samples of each class:
  - 50 seen classes;
  - 50 held-out classes, never seen in training (zero-shot);
  - per held-out class: fine-tuning on 100 samples, and the same model trained from scratch on those samples.
- Per-class baseline: the NB per-class Transolver-FiLM with 100 samples (`nb_runs/final`).

| Job | What | Queue | Estimate |
|-----|------|-------|----------|
| gg | all stages, resumable | BatchGPU, 48 GB host memory | likely 6-10 GPU-h. Worst case about 16 h, if batching gives no speed-up over NB's measured 28.8 ms per sample-step: pretraining 5 h, fine-tune + scratch 8 h, 40,000 CPU error evaluations at 0.07 s = 0.8 h, loading 0.1 h |

Host memory: the pooled set is about 12 GB (21,000 samples x ~7,000 nodes); the precheck prints the estimate.
GPU memory: one batch of 8 samples with FiLM width 64. The finite-element operators are not stored on the GPU; the
loss uses nodal weights and the exact L2/H1 errors are computed on the CPU.

GG competes for GPUs with the NB tasks still pending. Choose one of these:
- submit it after NB finishes (recommended; its score also needs the NB per-class results);
- submit it now as a single job.

## Commands

Laptop, PowerShell. This downloads both files, checks both md5s, and uploads only if both are right:

    cd $HOME\Downloads; $u='https://github.com/suhibamro/omar/raw/75c184fcb34e833f3fe38b4845ae0cad3414b034/transfer'; Invoke-WebRequest "$u/round_GG.tar.gz" -OutFile round_GG.tar.gz; Invoke-WebRequest "$u/go.sh" -OutFile go.sh; $a=(Get-FileHash round_GG.tar.gz -Algorithm MD5).Hash; $b=(Get-FileHash go.sh -Algorithm MD5).Hash; "$a $b"; if ($a -eq 'E9E922F51808EBD4BAABBECF4F1C45C3' -and $b -eq '73993A0E5FF37E2576C99B842B46B58D') { scp -O round_GG.tar.gz go.sh gole3157@cslogin.tu-ilmenau.de:~/ } else { 'MD5 WRONG - nothing uploaded' }

Cluster, read-only. This unpacks, checks 5 md5s, then runs the precheck. The precheck checks:
- the data of all 400 classes;
- the source of the five no_zoo functions GG uses;
- the NB class lists.

    cd ~/OMAR_z && tar xzf ~/round_GG.tar.gz && cd Practical_Examples/omar_pfem/verification_agent && S=$(md5sum ../../gg_job.sh round_gg.py gg_preregistration.json nb_preregistration.json ~/go.sh | cut -c1-8 | tr "\n" " "); echo "$S"; if [ "$S" = "3ca3fdaa d0f5202f 33ab82c9 415c9249 73993a0e " ]; then cd ~/OMAR_z/Practical_Examples && ~/miniconda3/envs/omar/bin/python -m omar_pfem.verification_agent.round_gg precheck; else echo "STOP: md5 differs, nothing done"; fi

Expected output:
- `3ca3fdaa d0f5202f 33ab82c9 415c9249 73993a0e`
- `train classes 350, held-out 50, seen-eval 50; problems 0`
- a line with the node counts and the memory estimate
- `ALL PRESENT`

If it prints `STOP`, do not submit; send me the output.

Submission, only after Omar's OK, on the cluster:

    cd ~/OMAR_z/Practical_Examples && bsub -J gg -gpu "num=1:mode=exclusive_process" -q BatchGPU -Q "EXCLUDE(3)" -R "select[hname!=makalu85] span[hosts=1] rusage[mem=48000]" -n 4 -W 24:00 -o gg.%J.out -e gg.%J.err < gg_job.sh

Status: `bash ~/go.sh status` (line gg). Results: `bash ~/go.sh fetch` (includes `gg_runs`, without the optimiser
checkpoint `pretrain.pt`). If the job reaches the 24 h limit, the same bsub line continues where it stopped.

## Short form (Omar, 26 Dec 22:05: "GG now")

One cluster line: unpack, 5 md5 checks, precheck, and bsub only if both pass (otherwise `STOP ...`, nothing submitted):

    cd ~/OMAR_z && tar xzf ~/round_GG.tar.gz && cd Practical_Examples/omar_pfem/verification_agent && S=$(md5sum ../../gg_job.sh round_gg.py gg_preregistration.json nb_preregistration.json ~/go.sh | cut -c1-8 | tr "\n" " "); echo "$S"; if [ "$S" = "3ca3fdaa d0f5202f 33ab82c9 415c9249 73993a0e " ]; then cd ~/OMAR_z/Practical_Examples && if ~/miniconda3/envs/omar/bin/python -m omar_pfem.verification_agent.round_gg precheck; then bsub -J gg -gpu "num=1:mode=exclusive_process" -q BatchGPU -Q "EXCLUDE(3)" -R "select[hname!=makalu85] span[hosts=1] rusage[mem=48000]" -n 4 -W 24:00 -o gg.%J.out -e gg.%J.err < gg_job.sh; else echo "STOP: precheck failed, nothing submitted"; fi; else echo "STOP: md5 differs, nothing done"; fi

Tested here in a stand-in home with a stand-in bsub, on four paths:
- the real precheck without the NB data: `STOP: precheck failed, nothing submitted`;
- precheck passing: bsub is called in `~/OMAR_z/Practical_Examples` with the arguments above, and gg_job.sh on stdin;
- go.sh changed: `STOP: md5 differs, nothing done`.

## Second upload (27 Dec 23:04 local): precheck fix

The first precheck on the cluster stopped with `problems 2`: `X108_generated/test200` and `X572_generated/test200` have
199 samples. Both are training classes outside the seen-eval list, so GG never reads their test sets. The precheck
now checks test sets only for the 100 evaluated classes, still requiring 200 there. This was added as an amendment to
`gg_preregistration.json` before any run. Only the tarball changes; go.sh stays 73993a0e (already on the cluster).
New commit 3605e4e063d42afca847e2d0af82fa38258bf352, tarball MD5 4817948121555F666CC142A8E7476246, file md5s
`3ca3fdaa d026085b 47863f3a 415c9249 73993a0e`.

Laptop (PowerShell):

    cd $HOME\Downloads; $u='https://github.com/suhibamro/omar/raw/3605e4e063d42afca847e2d0af82fa38258bf352/transfer'; Invoke-WebRequest "$u/round_GG.tar.gz" -OutFile round_GG.tar.gz; $a=(Get-FileHash round_GG.tar.gz -Algorithm MD5).Hash; $a; if ($a -eq '4817948121555F666CC142A8E7476246') { scp -O round_GG.tar.gz gole3157@cslogin.tu-ilmenau.de:~/ } else { 'MD5 WRONG - nothing uploaded' }

Cluster (check + submit in one line):

    cd ~/OMAR_z && tar xzf ~/round_GG.tar.gz && cd Practical_Examples/omar_pfem/verification_agent && S=$(md5sum ../../gg_job.sh round_gg.py gg_preregistration.json nb_preregistration.json ~/go.sh | cut -c1-8 | tr "\n" " "); echo "$S"; if [ "$S" = "3ca3fdaa d026085b 47863f3a 415c9249 73993a0e " ]; then cd ~/OMAR_z/Practical_Examples && if ~/miniconda3/envs/omar/bin/python -m omar_pfem.verification_agent.round_gg precheck; then bsub -J gg -gpu "num=1:mode=exclusive_process" -q BatchGPU -Q "EXCLUDE(3)" -R "select[hname!=makalu85] span[hosts=1] rusage[mem=48000]" -n 4 -W 24:00 -o gg.%J.out -e gg.%J.err < gg_job.sh; else echo "STOP: precheck failed, nothing submitted"; fi; else echo "STOP: md5 differs, nothing done"; fi

Tested here on the following paths:
- precheck passes: bsub runs in `~/OMAR_z/Practical_Examples` with gg_job.sh on stdin;
- the real precheck fails (no NB data here): `STOP: precheck failed, nothing submitted`;
- go.sh changed: `STOP: md5 differs`;
- the old tarball is still in `~/`: `STOP: md5 differs` (d0f5202f).

On stand-in data, the new precheck passes when two training classes (and X108/X572 themselves) have 199 test
samples, and stops when a seen-eval or held-out class has 199.

## Checks done here (26 Dec)

All of these were run through the same entry points as the job:
- `round_gg smoke` ran every stage on hand-made classes B-H on the CPU with tiny budgets. Resuming from the
  checkpoint was also tested, and the reloaded model gave the same zero-shot error.
- `gg_job.sh` was run with stand-ins for conda and nvidia-smi:
  - without CUDA: exit 3 with `PRECHECK FAILED`;
  - with CUDA faked but no NB data: the precheck prints `STOP: data incomplete`, and the job stops before training.
- The cluster line was run on a copy of the tree in a stand-in home:
  - right files: the md5 line, then the precheck, which stops here only because the NB data is cluster-only;
  - `nb_preregistration.json` changed: `STOP: md5 differs`.
- The five no_zoo functions have the same source in the round-NB bundle's no_zoo.py and in the current one. Their
  md5s are checked at run time.

## Not tested here

- GPU speed, GPU memory and the real NB data were not available here.
- The precheck covers the data. A missing CUDA device leads to exit 3 and a requeue.
- A diverged loss stops with a message naming the stage and epoch.
- `nvidia-smi` writes `gg_runs/nvidia_smi.csv` every 10 s, in the format read by `round_figures gpu`
  (utilisation, memory, power). The training curves come from `pretrain.json`.
