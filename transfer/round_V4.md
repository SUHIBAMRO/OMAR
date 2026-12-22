# Round V4: experiments for the open items of the group standard (22 Dec 2026)

**Why.** Professor Rabczuk sent the group standard "NO paper minimum requirements V4" on 22 Dec. The gap analysis
(`verification_workflow/requirements_V4_gap_analysis.md`, automatic check `requirements_v4.py`) found these
items open: data-driven resolution study (3), 2 x 5 resolution transfer (4), early stopping with audit (12),
true out-of-distribution tests (14), batching and memory scaling with an equal-memory comparison (10, 11). This
round covers them with the existing tools (round MS's manufactured solutions and solver, no_zoo's operators,
fem_fast's GPU FEM). Pre-registration `v4_preregistration.json` (frozen 2026-12-22T18:24 UTC, hypotheses
V1-V11). Not covered, reported as open: physics-only and hybrid training on the same backbone; training
batch-size sensitivity at equal optimiser steps.

| Part | What | Jobs |
|---|---|---|
| R | 6 manufactured families (MS_B/D/G smooth/steep): training data solved independently at two levels + mixed; tests at 6 levels (2 coarser, training, 2 finer for each model); validation sets; strain and wavenumber OOD sets; deeponet + transolver_film, l2 and l2h1; early-stopping snapshots every 10 epochs; all errors against the exact field | v4data[1-6] (CPU), v4[1-6] (GPU) |
| B | classes B, C, F: operator inference batch sweep (1 ... 256) with peak memory and fp16 at levels 32 and 64; FEM cuDSS batch sweep 1-32 with peak memory | v4[7-9] (GPU, no data job needed) |

Estimates: data about 30 CPU-h in all (6 tasks, 8 cores each, a few hours); GPU about 2-4 h per task.

**Clean-room test (passed).** Code byte-identical apart from the test sizes (6 training, 3 validation, 3 test,
2 OOD samples, 20 epochs, batch cap 4, CPU): MS_D_smooth all splits (reference FEM vs exact 7.7e-3 at level 2 down
to 7.6e-7 at level 64), all 12 operators with exact-field errors at 6 levels, OOD and the early-stopping curve;
B_nh_cook batch sweeps at levels 32 and 64 for both operators; score and compact run; 0 FAILED. The FEM batch
sweep needs a GPU (not testable locally); it uses the fem_fast functions already run on the cluster in rounds
NG and gputime; fem_fast at level 64 checked on the CPU (B, 31,898 DOF, converged).

## Steps (bundle `transfer/round_V4.tar.gz`, md5 004e792e100d1eaed14ea6cb9aa0bb57)

1. Download: https://github.com/suhibamro/omar/raw/claude/claude-code-question-d307wp/transfer/round_V4.tar.gz
2. `scp -O $HOME\Downloads\round_V4.tar.gz gole3157@cslogin.tu-ilmenau.de:~/`
3. On the cluster (one line):

       md5sum ~/round_V4.tar.gz && cd ~/OMAR_z && tar xzf ~/round_V4.tar.gz && cd Practical_Examples && bsub -J "v4data[1-6]" -q Batch72 -R "span[hosts=1] rusage[mem=48000]" -n 8 -W 72:00 -o v4data.%J.%I.out -e v4data.%J.%I.err < v4_data_job.sh && bsub -J "v4[1-6]" -w "ended(v4data)" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu91 makalu94 makalu96" -R "span[hosts=1] rusage[mem=64000]" -n 4 -W 24:00 -o v4.%J.%I.out -e v4.%J.%I.err < v4_job.sh && bsub -J "v4[7-9]" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu91 makalu94 makalu96" -R "span[hosts=1] rusage[mem=64000]" -n 4 -W 24:00 -o v4.%J.%I.out -e v4.%J.%I.err < v4_job.sh

   Expected: the md5 line and 3 "Job <...> is submitted".

The bundle's `no_zoo.py` is the same as in round_NB.tar.gz (md5 a2b6a955...), so the two bundles can be unpacked
in either order.

## Checks (when bjobs shows none of these jobs)

    cd ~/OMAR_z/Practical_Examples && for p in v4data v4; do echo "$p: ok=$(grep -l 'Successfully completed' $p.*.out | wc -l) files=$(ls $p.*.out | wc -l) FAILED=$(cat $p.*.out | grep -c '^FAILED') Traceback=$(cat $p.*.err 2>/dev/null | grep -c Traceback) EXCLUDED=$(cat $p.*.out | grep -c EXCLUDED)"; done

## Retrieval (JSON only)

    cd ~/OMAR_z/Practical_Examples/omar_pfem/verification_agent && tar czf ~/round_V4_results.tar.gz v4_runs && md5sum ~/round_V4_results.tar.gz

Then `scp -O gole3157@cslogin.tu-ilmenau.de:~/round_V4_results.tar.gz $HOME\Downloads\` and upload it in the chat.
