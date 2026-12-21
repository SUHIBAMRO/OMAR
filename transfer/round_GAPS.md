# All remaining gap items in one bundle (21 Dec)

This bundle replaces `round_MS.tar.gz`; do not submit that one. It carries every remaining item of the gap audit
(`verification_workflow/2026-12-21_gap_audit.md`) that needs the cluster.

| Job | What | Pre-registration |
| --- | --- | --- |
| `msdata[1-32]` + `ms[1-6]` | MMS on the 2D platform: 12 geometries x smooth/steep, plus Mooney-Rivlin and Arruda-Boyce on C and G (32 classes); FEM and two neural operators against the exact solution | `ms_preregistration.json` (amended before data, 16:45 UTC) |
| `ms3data[1-12]` + `ms3[1-6]` | MMS on the six 3D classes (12 classes), the new optimised 3D GPU solver, and the 3D break-even | `ms3_preregistration.json` (17:00 UTC) |
| `gputime` | the cuDSS-versus-MKL claim on our matrices; the optimised solver at the reference levels (data-generation cost) | `gpu_timing_preregistration.json` (16:49 UTC) |
| `pdata[1-48]` | 100 training and 25 more test samples for every verified generated class (starts after `repilot2`) | data only |

Already done locally, nothing to submit:
- p- and hp-refinement at the re-entrant corner (`pq_refine_*`);
- Mooney-Rivlin and Arruda-Boyce in 3D (`materials3d*`).

Bundle: `transfer/round_GAPS.tar.gz`, md5 `a6e9f8fb40971887d69e89e4b98602e3`, 21 files.

What the checks showed:
- Every new module imports in a copy of the repository without the bundle's results.
- The array jobs pick the right class for their index.
- The job scripts pass `bash -n`.
- The changes to `general3d.py` and `geometry3d_nh.py` are additive: a setup-only hook, and the two new materials. The neo-Hookean path is unchanged, so the running 3D jobs are not affected.

## Steps

0. Check the free disk space (the new data take about 15-25 GB in total):

       df -h ~ | tail -1; du -sh ~/OMAR_z

1. Download the bundle:
   https://github.com/suhibamro/omar/raw/claude/claude-code-question-d307wp/transfer/round_GAPS.tar.gz
2. Copy it to the cluster from PowerShell:

       scp -O $HOME\Downloads\round_GAPS.tar.gz gole3157@cslogin.tu-ilmenau.de:~/

3. On the cluster (one line):

       md5sum ~/round_GAPS.tar.gz && cd ~/OMAR_z && tar xzf ~/round_GAPS.tar.gz && cd Practical_Examples && bsub -J "msdata[1-32]%16" -q Batch72 -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 72:00 -o msdata.%J.%I.out -e msdata.%J.%I.err < ms_data_job.sh && bsub -J "ms[1-6]" -w "ended(msdata)" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu91 makalu94 makalu96" -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o ms.%J.%I.out -e ms.%J.%I.err < ms_job.sh && bsub -J "ms3data[1-12]" -q Batch72 -R "span[hosts=1] rusage[mem=64000]" -n 8 -W 72:00 -o ms3data.%J.%I.out -e ms3data.%J.%I.err < ms3_data_job.sh && bsub -J "ms3[1-6]" -w "ended(ms3data)" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu91 makalu94 makalu96" -R "span[hosts=1] rusage[mem=48000]" -n 4 -W 24:00 -o ms3.%J.%I.out -e ms3.%J.%I.err < ms3_job.sh && bsub -J gputime -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu91 makalu94 makalu96" -R "span[hosts=1] rusage[mem=64000]" -n 8 -W 12:00 -o gputime.%J.out -e gputime.%J.err < gpu_timing_job.sh && bsub -J "pdata[1-48]%30" -w "ended(repilot2)" -q Batch72 -R "span[hosts=1] rusage[mem=24000]" -n 4 -W 72:00 -o pdata.%J.%I.out -e pdata.%J.%I.err < platform_data_job.sh

## Expected times

All times count from when a job starts. The GPU jobs queue behind the running `z3` and `ng` tasks.

- `msdata`: about 1 hour per class, 16 classes at a time.
- `ms`: about 3-4 hours per task.
- `ms3data`: 3-5 hours per class.
- `ms3`: about 3-5 hours per task.
- `gputime`: about 1 hour.
- `pdata`: about 2 hours per block, 30 blocks at a time.

## Retrieval (when bjobs shows none of these jobs)

    cd ~/OMAR_z/Practical_Examples/omar_pfem/verification_agent && tar czf ~/round_GAPS_results.tar.gz ms_runs/*/*.json ms3_runs/*/*.json gpu_timing_runs ng_runs/*/*_manifest.json && md5sum ~/round_GAPS_results.tar.gz
