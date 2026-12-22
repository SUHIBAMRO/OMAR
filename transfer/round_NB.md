# Round NB: the platform at a larger scale (22 Dec 2026)

**Why.** Professor Rabczuk (22 Dec) asked whether the 82 classes each have about 200-1000 concrete problems for
the neural operators, and whether the full agentic loop was tested on them. This round enlarges all three
numbers with the existing code only (no new method):

| | Before | After round NB |
|---|---|---|
| Classes through the agentic loop | 1,082 (82 in M2 + 1,000 in K) | 6,082 (+5,000: X1157-X6156) |
| Problems per class for the operators | 125 (100 training + 25 test) | 1,200 (1,000 training + 200 test) on 400 classes |
| Classes with trained operators | 38 | 438 (deeponet on 400 with 100/250/500/1000 samples; transolver_film on 200 of them with 100/1000) |

The 400 classes include all 82 verified classes of round M2 and the 24 of round NG. Pre-registration:
`nb_preregistration.json` (frozen 2026-12-22T15:12 UTC; hypotheses NB1-NB6 and NBK1-NBK5, the class lists).

**Clean-room test (passed).** The bundle code (byte-identical apart from the test sizes) was run in a clean copy
on class X001 with 12 training and 4 test samples, 2 epochs, CPU: data 12/12 + 4/4, FEM bench (agreement with
scikit-fem 1e-13), deeponet n = 3/6/9/12 and transolver_film n = 3/12 with full QoIs and the test200 errors,
break-even and score; 0 FAILED, 0 Traceback. Every other file the jobs use is unchanged from earlier bundles. Rebuilt 22 Dec evening with the no_zoo.py of
round V4 (identical in both bundles; its new options are off by default, so round NB's code path is unchanged).

## Jobs

| Job | What | Queue | Estimate |
|-----|------|-------|----------|
| nbdata[1-200]%40 | 1,000 + 200 samples for 400 classes, 2 classes per task | Batch72, 4 cores | about 1,750 CPU-h, about half a day; about 75 GB |
| nbgen[1-1000]%60 | 5,000 new classes, 5 per task (pilot, 10 test samples, coarse FEM), after nbdata | Batch72, 4 cores | about one week; about 8 GB |
| nb[1-200]%8 | FEM bench + operators, 2 classes per task, after nbdata | BatchGPU | about 1,000 GPU-h, about 8-10 days |

nbgen and nb run at the same time (CPU and GPU queues), both after nbdata, so that at most 240 CPU cores of the
shared Batch72 queue are used by this round at any time.

## Pre-flight checklist

- **Round MS-R first.** msR/ms3R still use the GPUs. Unpacking this bundle does not change any file they use
  (`no_zoo.py` gets an optional argument, default unchanged; `generated_classes.json` only gets new entries at
  the end). The nb GPU jobs queue behind them by themselves.
- **Disk:** about 85 GB new. Check the free space and your quota first (step 3a). Stop if less than 150 GB are free.
- **Array size:** nbgen has 1,000 tasks. If bsub refuses it ("array size"), submit `nbgen[1-500]%30` and
  `nbgen[501-1000]%30` instead (same script, same indices).
- **Resume:** every class, split and result is skipped if it exists, so a stopped task can simply be submitted
  again.
- **Output:** `no_runs/<class>/train1000.npz`, `test200.npz`, `ng_runs/<class>/*_manifest.json`,
  `nb_runs/<class>/bench.json`, `nb_runs/final/<class>/*.json`, `no_runs/X1157_generated` ... `X6156_generated`.

## Steps (bundle `transfer/round_NB.tar.gz`, md5 a2b6a9554d9ca174fa8327d227284753)

1. Download: https://github.com/suhibamro/omar/raw/claude/claude-code-question-d307wp/transfer/round_NB.tar.gz
2. `scp -O $HOME\Downloads\round_NB.tar.gz gole3157@cslogin.tu-ilmenau.de:~/`
3. On the cluster:

   a. space check (send me the output if unsure):

       quota -s; df -h ~; du -sh ~/OMAR_z

   b. one line: check, unpack, submit the three jobs:

       md5sum ~/round_NB.tar.gz && cd ~/OMAR_z && tar xzf ~/round_NB.tar.gz && cd Practical_Examples && bsub -J "nbdata[1-200]%40" -q Batch72 -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 72:00 -o nbdata.%J.%I.out -e nbdata.%J.%I.err < nb_data_job.sh && bsub -J "nbgen[1-1000]%60" -w "ended(nbdata)" -q Batch72 -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 72:00 -o nbgen.%J.%I.out -e nbgen.%J.%I.err < nb_gen_job.sh && bsub -J "nb[1-200]%8" -w "ended(nbdata)" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu91 makalu94 makalu96" -R "span[hosts=1] rusage[mem=48000]" -n 4 -W 24:00 -o nb.%J.%I.out -e nb.%J.%I.err < nb_job.sh

   Expected: the md5 line and 3 "Job <...> is submitted".

## Checks (when bjobs shows none of these jobs)

    cd ~/OMAR_z/Practical_Examples && for p in nbdata nbgen nb; do echo "$p: ok=$(grep -l 'Successfully completed' $p.*.out | wc -l) files=$(ls $p.*.out | wc -l) FAILED=$(cat $p.*.out | grep -c '^FAILED') Traceback=$(cat $p.*.err 2>/dev/null | grep -c Traceback) EXCLUDED=$(cat $p.*.out | grep -c EXCLUDED)"; done

## Retrieval (JSON only, a few MB)

    cd ~/OMAR_z/Practical_Examples/omar_pfem/verification_agent && tar czf ~/round_NB_results.tar.gz --exclude='*.npz' nb_runs ng_runs no_runs/X{1157..6156}_generated 2>/dev/null; md5sum ~/round_NB_results.tar.gz

Then `scp -O gole3157@cslogin.tu-ilmenau.de:~/round_NB_results.tar.gz $HOME\Downloads\` and upload it in the chat.
Partial retrievals while the round runs are fine (the score waits for the minimum usable counts).
