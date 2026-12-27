# Round GGH: round GG's pooled operator with a gradient term in the loss (GPU, one job)

Pre-registered in `ggh_preregistration.json`: 5 hypotheses, frozen 27 Dec 2026 14:17 UTC, before any GPU run.

New files only: `round_ggh.py`, `ggh_preregistration.json` and `ggh_job.sh`. There is also a new `go.sh`, which adds
`ggh` to `status` and `ggh_runs` to `fetch`. GGH imports round GG's `round_gg.py` unchanged; the cluster copy is
checked by md5 below. No module used by a running job (NB, LP, VB, BSA) is changed or shipped.

## What changes against round GG

Only the training loss. Every stage (pretraining, fine-tuning, scratch) uses relative L2 with GG's nodal weights plus
the relative H1 seminorm. Round NB's per-class operators use the same sum.

Everything else is round GG's code: the same 350 / 50 / 50 classes, the same samples, model, optimiser, epochs, seeds
and evaluation. Results go to `ggh_runs/`; `gg_runs/` is only read.

The job also repeats GG's fine-tuning for the 3 probe classes (X748, X107, X992), with GG's own code, and stores the
small model files (about 1 MB each). The GG and GGH stress and gradient-error maps are drawn locally from these after
the fetch.

## Time and memory

| | Measured or expected |
|---|---|
| Round GG, measured (makalu91) | pretraining 1.73 h; fine-tune + scratch 2.0 h; whole job 4.3 h |
| GGH, expected | the H1 term adds about 1-6 ms CPU per sample per step: pretraining 2-4 h, whole job about 6-9 h |
| GGH, worst case | 3x GG's training time: about 12 h, below the 24 h limit; a resubmission continues where it stopped |
| Host memory | as GG: pooled set about 12 GB, request 48 GB |
| GPU memory | GG peak 6.3 GiB; the H1 term adds under 1 MB per sample |

## Commands

Laptop, PowerShell. This downloads both files, checks both md5s, and uploads only if both are right:

    cd $HOME\Downloads; $u='https://github.com/suhibamro/omar/raw/0eb48f1474ab6e53617e5b776052c5a8dd2bbdeb/transfer'; Invoke-WebRequest "$u/round_GGH.tar.gz" -OutFile round_GGH.tar.gz; Invoke-WebRequest "$u/go.sh" -OutFile go_ggh.sh; $a=(Get-FileHash round_GGH.tar.gz -Algorithm MD5).Hash; $b=(Get-FileHash go_ggh.sh -Algorithm MD5).Hash; "$a $b"; if ($a -eq '6FA08E0A6037A160820A9AEB34C360F9' -and $b -eq '7952ACE4436944DDF60E26F4B5367D5E') { scp -O round_GGH.tar.gz go_ggh.sh gole3157@cslogin.tu-ilmenau.de:~/ } else { 'MD5 WRONG - nothing uploaded' }

Cluster, read-only (nothing is submitted). This command:
1. installs the new go.sh;
2. unpacks the bundle;
3. checks 7 md5s: the 3 new files, round GG's code and model, the NB class lists, and go.sh;
4. runs the precheck. The precheck checks the data of all 400 classes, the five no_zoo functions, the probe classes,
   GG's model and fine-tune results, and the H1 loss against the shared FE operators on 20 real samples.

    cp ~/go_ggh.sh ~/go.sh && cd ~/OMAR_z && tar xzf ~/round_GGH.tar.gz && cd Practical_Examples/omar_pfem/verification_agent && S=$(md5sum ../../ggh_job.sh round_ggh.py ggh_preregistration.json round_gg.py nb_preregistration.json gg_runs/pretrained_model.pt ~/go.sh | cut -c1-8 | tr "\n" " "); echo "$S"; if [ "$S" = "a4978d55 8b56a252 2bed5911 d026085b 415c9249 68b209c5 7952ace4 " ]; then cd ~/OMAR_z/Practical_Examples && ~/miniconda3/envs/omar/bin/python -m omar_pfem.verification_agent.round_ggh precheck; else echo "STOP: md5 differs, nothing done"; fi

Expected output:
- `a4978d55 8b56a252 2bed5911 d026085b 415c9249 68b209c5 7952ace4`
- `train classes 350, held-out 50, seen-eval 50; problems 0`
- a line with the node counts and the memory estimate
- `ALL PRESENT`
- `loss check on 20 samples: H1 term vs no_zoo.fe_ops (order 2) max rel diff` about 1e-12, and the order-6 difference
  about 1e-5 to 1e-4
- `GGH precheck ok`

If it prints `STOP`, do not submit; send me the output.

Submission, only after Omar's OK, on the cluster (one GPU job; makalu85 and makalu94 are excluded):

    cd ~/OMAR_z/Practical_Examples && bsub -J ggh -gpu "num=1:mode=exclusive_process" -q BatchGPU -Q "EXCLUDE(3)" -R "select[hname!=makalu85 && hname!=makalu94] span[hosts=1] rusage[mem=48000]" -n 4 -W 24:00 -o ggh.%J.out -e ggh.%J.err < ggh_job.sh

Status: `bash ~/go.sh status` shows a `ggh` line. In `ggh.<job>.out`:
- `pretrain: 21000 samples of 350 classes loaded`;
- the loss check;
- one line per epoch, with the L2 and H1 terms and the seconds per epoch.

Results: `bash ~/go.sh fetch` includes `ggh_runs` with the model files. The optimiser checkpoint `pretrain.pt` is
left out.

## After the fetch (local)

    python -m omar_pfem.verification_agent.round_ggh score     -> ggh_score.json (GGH5 interim while NB is incomplete)
    python -m omar_pfem.verification_agent.round_ggh probe     -> ggh_probe/ (9 locally solved probe samples, 4 models)
    python -m omar_pfem.verification_agent.round_figures ggh   -> figures/ggh/

## Tested locally

All tests ran through the same entry points the job uses (`python -m ...`):

- **Smoke run** on the hand-made classes B-H with tiny budgets: GG first, then GGH with the probe stage.
- **Resume:** the run was killed after the first pretraining epoch. It continued from the checkpoint with the same
  loss, and a third start did no work.
- **H1 term against the shared operators:** 1.1e-12. Against the order-6 evaluation: 3.9e-5.
- **Probe step:** run on the real probe samples, with GG's weights standing in for GGH's. GG's stored zero-shot
  prediction was reproduced exactly.
- **Score and all figures:** run on fake complete data.
- **Job script:** exits with code 3 on a host without CUDA.
- **go.sh status and fetch:** checked in a fake home directory.
- **This cluster command:** run in an isolated copy, with the same md5 line.

## Not tested locally

- **The GPU itself.** The CUDA path is guarded: exit 3 if there is no CUDA device, and STOP if the loss check fails.
- **The NB data on the cluster.** The precheck reads every file first, and GG already ran on the same files.
- **GPU timing.** The epoch lines in the log show it early. If pretraining is slower than 20 min per epoch, the job
  still fits in 24 h for 30 epochs, and a resubmission continues.
- **Bitwise reproducibility.** GGH is not bitwise reproducible, because the element gather accumulates in varying
  order. The smoke runs differed by up to 1.1e-7. The repeated GG fine-tune records the size of such differences on
  the GPU.
