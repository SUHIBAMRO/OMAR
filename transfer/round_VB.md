# Round VB: round V4 with 1,000 training samples and three seeds

Pre-registered in `vb_preregistration.json` (8 hypotheses, frozen 23 Dec 10:26 UTC, before any data of this round).
Only new files: `round_vb.py`, `vb_preregistration.json`, `vb_data_job.sh`, `vb_job.sh`. No existing module is
changed, so the running NB jobs are not affected. It uses round V4's test, validation and OOD sets on the cluster
(`no_runs/MS_*/v4_*.npz`), unchanged.

## Jobs

| Job | What | Queue | Estimate |
|-----|------|-------|----------|
| vbdata[1-6] | 1,000 new training samples per family, solved at both V4 training levels | Batch72, 8 cores, 32 GB | about 4 CPU-h in all, under an hour per task |
| vb[1-36]%8 | family x architecture x seed: 4 models with 1,000 samples (+ 4 with 100 for seeds 1, 2) | BatchGPU, 64 GB | about 190 GPU-h; worst task about 13 h (limit 24 h) |

Worst task: Transolver-FiLM on MS_D_steep (V4: 962 s per model with 100 samples, so about 2.7 h with 1,000), 4 such
models plus 4 with 100 samples. A task that hits the 24 h limit resumes from its last finished model when it is
submitted again. Memory: about 6 MB per training sample (measured), about 10 GB per model with the fine test meshes.
The GPU jobs share the four GPU hosts with round NB and wait in the queue.

## Checks built into the code

- `data` stops with a clear message if any round V4 set it needs is missing on the cluster.
- A model with 1,000 samples stops if more than 10% of the requested training samples were excluded.
- Every run is resumable; `round_vb check` lists what exists (read-only).

## Steps

1. Download `round_VB.tar.gz` and check its md5 (value in the chat).
2. `scp -O $HOME\Downloads\round_VB.tar.gz gole3157@cslogin.tu-ilmenau.de:~/`
3. Unpack and check: `ssh gole3157@cslogin.tu-ilmenau.de "cd ~/OMAR_z && tar xzf ~/round_VB.tar.gz && md5sum Practical_Examples/omar_pfem/verification_agent/round_vb.py"`
4. Read-only pre-check that the round V4 sets VB reads are there (12 per family: 100-sample training sets and
   validation sets at t1 and t2, six test levels, two OOD sets); it must print `ALL PRESENT`:
   `ssh gole3157@cslogin.tu-ilmenau.de "cd ~/OMAR_z/Practical_Examples && ~/miniconda3/envs/omar/bin/python -m omar_pfem.verification_agent.round_vb precheck"`
5. After Omar's OK, on the cluster in `~/OMAR_z/Practical_Examples`:
   - `bsub -J "vbdata[1-6]" -q Batch72 -R "span[hosts=1] rusage[mem=32000]" -n 8 -W 24:00 -o vbdata.%J.%I.out -e vbdata.%J.%I.err < vb_data_job.sh`
   - `bsub -J "vb[1-36]%8" -w "ended(vbdata)" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu91 makalu94 makalu96" -R "span[hosts=1] rusage[mem=64000]" -n 4 -W 24:00 -o vb.%J.%I.out -e vb.%J.%I.err < vb_job.sh`
6. Status: `bash ~/go.sh status` (new go.sh: lines vbdata and vb). Results: `bash ~/go.sh fetch` (includes vb_runs).
