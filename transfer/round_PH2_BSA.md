# Rounds PH2 and BSA (24 Dec 2026) - improved experiments

Omar, 24 Dec: "make everything as exact, correct and good as possible". Two new rounds, both pre-registered before
any run (no smoke test either), new files only (round_phys, round_bs unchanged):

- **PH2** (`round_ph2.py`, `ph2_preregistration.json`, frozen 2026-12-24T16:44:45 UTC): round PH found that physics-only
  and data-L2 models invert the deformation somewhere in 20-25 of 25 test samples. PH2 adds a point-wise admissibility
  penalty V = sum_q max(0.05 - det F, 0)/0.05 (every quadrature point counts equally; one inverted point costs >= 1),
  as `physics_adm` and `l2h1_adm`, and repeats l2, l2h1, physics with **three seeds** (0, 1, 2). 8 hypotheses PA1-PA8.
  12 tasks = 4 classes x 3 seeds, each 2 architectures x 5 modes.
- **BSA** (`round_bsa.py`, `bsa_preregistration.json`, frozen 2026-12-24T16:47:40 UTC): round BS ran entirely on one
  H100. BSA = round BS unchanged on **A100** GPUs (output `bsa_runs/`), requested with `-R "a100"` as in the HPC
  centre's `batch.1gpu`; the code exits 3 on a non-A100 GPU (requeued). 5 hypotheses BA1-BA5. 40 tasks as round BS.

Bundle: `transfer/round_PH2_BSA.tar.gz` at commit `96b6289e76a3cf67ef4b6b38940d0d69277b22e1`

| file | md5 |
|---|---|
| round_PH2_BSA.tar.gz | a2eded5a4434621d2a61acaf8ef933c7 |
| go.sh | 781fb649813d51525a3acd39838b3cac |
| round_ph2.py | 1202d7717c733666c306bb338d63aa3e |
| round_bsa.py | 58dea9c72a065c35d3e0b8a5772fb5eb |
| round_bs.py | 64caf45a93e115acd3d8cfdb274ab403 (cluster has f55fbd0b; the difference is in the scoring only, training identical) |
| ph2_job.sh | 3d84e7b1a0fd539916452df75bcf59df |
| bsa_job.sh | 8a7faf4dee27a438463157d0c4548d29 |

## Steps (Omar)
1. PowerShell (laptop): download the bundle and go.sh from the commit given in chat, check the two MD5 values, scp both to
   the cluster.
2. Cluster: `cd ~/OMAR_z && tar xzf ~/round_PH2_BSA.tar.gz && md5sum <key files>` (values in chat).
3. Read-only check: `cd ~/OMAR_z/Practical_Examples && ~/miniconda3/envs/omar/bin/python -m omar_pfem.verification_agent.round_ph2 precheck`
   -> `4 classes, 12 tasks (class x seed), 10 runs each: ALL PRESENT`.
4. (after Omar's OK) submit, one line each, no host names:
   - `bsub -J "ph2[1-12]%6" -gpu "num=1:mode=exclusive_process" -q BatchGPU -Q "EXCLUDE(3)" -R "span[hosts=1] rusage[mem=48000]" -n 4 -W 8:00 -o ph2.%J.%I.out -e ph2.%J.%I.err < ph2_job.sh`
   - `bsub -J "bsa[1-40]%6" -gpu "num=1:mode=exclusive_process" -q BatchGPU -Q "EXCLUDE(3)" -R "a100 span[hosts=1] rusage[mem=32000]" -n 4 -W 8:00 -o bsa.%J.%I.out -e bsa.%J.%I.err < bsa_job.sh`
5. Check: `bash ~/go.sh status` (prefixes ph2, bsa; PRECHECK_FAILED = requeued elsewhere). Fetch: `bash ~/go.sh fetch`
   (includes ph2_runs, bsa_runs, without the prediction .npz files).

## Tested locally (isolated copy, same entry points)
- PH2 `round_ph2 gpu 10 --device cpu --epochs 1` (class G, seed 0): all 10 runs (2 architectures x 5 modes), label
  residual and label-admissibility checks pass, outputs in ph2_runs/; precheck lists missing classes correctly; a second
  run does no work; the score runs on a simulated complete set.
- BSA `round_bsa gpu 1 --device cpu --epochs 1`: writes only to bsa_runs/ (bs_runs untouched); the A100 guard exits
  with code 3 on a simulated H100; `round_bsa score` on a copy of the H100 results reproduces round BS exactly
  (BA1 3/8 = BS3, BA2 7/7, BA3 70/70, BA4 7/7 = BS1, BA5 8/8 = BS2).
- Job scripts through bash: the precheck exits 3 without CUDA (ph2, bsa).
- Time limits from the worst measured runs (not the mean): PH run <= 1,245 s -> ~2 h per PH2 task; BS model <= 3,629 s
  on an H100, at most two per task -> `-W 8:00` for both (A100 up to ~2x slower); the limit also stops a hung task.

## Not testable here, and how it is guarded
- GPU success path: the training code is the one of rounds PH and BS, which ran on these GPUs; new code is only the
  penalty (tested on CPU) and the output directory.
- Whether `-R "a100"` is a valid resource on BatchGPU: it is the string of the HPC centre's own batch.1gpu. If bsub
  rejects it, nothing is submitted (error at once).
- PH2 physics modes need gmsh on the node (stored-mesh discretisations): precheck exit 3 -> requeue.

## Also noticed
- bs[9] of round BS (G, DeepONet, batch 8, seed 1) has been running for more than 17 h on makalu85 although such a model
  takes minutes; it is probably hung. Its 24 h limit ends it at about 23:16 on 24 Dec. Check: `tail -3 ~/OMAR_z/Practical_Examples/bs.3734934.9.out`.

## Amendment 24 Dec 22:30: WITHDRAWN 22:20 after the read-only check (nothing was killed or resubmitted)
Check `bhosts -gpu -w` showed that LSF does not know the GPU models of the A100/H100 hosts (MODEL '--'). It also reserves gmem far above the physical memory: 144G on a 40 GB GPU of makalu85, which is gmem times slots. So gmem=48G would NOT exclude makalu85, and the plan below is not used.
`bhosts -R "a100"` also lists H100 and other GPU hosts (makalu95, 96, 97-100, ...). `-R "a100"` therefore does NOT restrict BSA to A100s; round_bsa's own check (exit 3 if the GPU name lacks "A100", requeued by EXCLUDE(3)) is what guarantees A100 results.
Current decision: leave ph2[1]/bsa[1] running (they hold makalu85's free GPUs, so no further tasks land there) and ask the HPC centre to fix makalu85.

### Original (withdrawn) text
The first tasks ph2[1] and bsa[1] hung on makalu85: RUN for about 580 s with no CPU time and 712 KB of memory, the same pattern as bs[9] and nb[11] before them.
The HPC centre asked us not to name hosts. The arrays are therefore resubmitted with a GPU-memory request instead: `gmem=48G` in `-gpu`, the same option the centre's batch.1gpu uses with 24G.
Only GPUs with more than 40 GB can satisfy it: makalu94 (A100 80 GB) and makalu96 (H100 NVL). The 40 GB A100 hosts, makalu85 among them, are excluded.
- BSA keeps `-R "a100"`, so it can only run on A100 80 GB GPUs. These are still A100s: the pre-registration and round_bsa's check (the name contains "A100") are unchanged, and every result records gpu_name.
- Job scripts, code and pre-registrations are unchanged; only the bsub line differs.
- nb[11] (3736186) is resubmitted the same way. bs[9] (3736185) stays as it was, because its siblings all ran on the H100 and throughput is compared within one GPU type; its 2 h limit bounds a hang.
