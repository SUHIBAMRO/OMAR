# Round LSD (LS phase 2): data at the verified mesh level. Guide (prepared 31 Dec 2026; nothing submitted)

## What it is
The second cluster step of the large-scale study, after the pilot (round LS, scored 8/10 on 30 Dec). Omar, 31 Dec:
"arrange the millions topic so we run it in the morning". Finite elements only, no neural operator yet.

For four 3D bodies, every sample of round Z3's own parameter sets (20 test + 100 training samples per body, the same
parameters as round Z3) is solved at the mesh level the pilot verified:

| body | level | unknowns of the pilot corner | why this level |
|---|---|---|---|
| T1 plate with hole | 32 | 774,873 | d(32, 64) = 8.28e-5 <= 1e-4 |
| C2 cube with spherical cavity | 12 | 70,335 | d(12, 24) = 7.17e-5 |
| C3 twisted cuboid | 32 | 1,132,095 | d(32, 64) = 5.95e-5 |
| C4 hollow sphere | 24 | 2,309,490 | error against the exact solution 3.11e-5 (chosen after the pilot: labelled) |

Sample sizes differ from the corner (C2 up to 1.7x, C3 up to 1.4x, C4 up to 1.2x more unknowns), so the memory guard
uses each sample's own unknowns (after its setup). The time guard does not: before the first sample of a job it takes
3x the pilot corner's time, then 1.5x the slowest finished sample of the job (clock time, failed load-step attempts
included). C5 and C6 are left out: no affordable level met the criterion.

Every sample is checked (numbering, file read back bit for bit, no inverted element, residual against the linearised
full-load right-hand side, C3 included; C4 against the exact solution) and stored as one npz per sample
(`ls_runs/data/<body>/<split>_<k>.npz` with the keys nodes, elements, u, flags, vm, params, level) + a `.json` row + a
small surface file. Spot checks: for test samples 0, 1, 2 of T1, C2 and C3 the level 2n is solved too and d(n, 2n) is
recorded.

Pre-registration: `lsd_preregistration.json` (frozen before any LSD data; the levels, bodies and sizes were chosen
after the pilot's score, and the file says so in `post_hoc_labels`). Acceptance: LSD1 (>= 114 of 120 samples ok per
body), LSD2 (C4: every sample's exact error <= 1e-4), LSD3 (all three spot checks of a body <= 1e-4). Changes after
the freeze go, labelled, into `lsd_amendments.json` (never into the frozen plan); the score prints them.

## Jobs (4 bsub lines, all CPU solves)
| job | queue | elements | memory reserved | expected time per element |
|---|---|---|---|---|
| `lsdf[1,13,25]` (first chunk of T1, C2, C3: test samples 0-9) | Batch72, 72 h | 3 | 64 GB | as below |
| `lsd[2-12,14-24,26-36]` (T1, C2, C3) | Batch72, 72 h | 33 | 64 GB | T1 about 35-40 min, C2 about 5 min, C3 about 1.5-2.5 h |
| `lsd[37-48]` (C4) | Batch72, 72 h | 12 | 96 GB | about 2.3-2.5 h |
| `lsds[1-9]` (spot checks; start after `lsdf` has ended) | BatchGPU, 24 h | 9 | 200 GB | T1 about 50 min, C2 about 15-20 min, C3 about 1.7-2.4 h |

The spot checks wait for `lsdf` so that they read level n of test samples 0-2 from the stored data (same mesh as the
label); the score reports for each spot check whether the stored label is ok and has the spot's level-n mesh
(`label_verified`).

The expected times above are a planning estimate: the pilot's time per level (setup + Newton; at most its clock time per
level) scaled by each sample's unknowns to the power 1 to 1.2, with the sample sizes of the cluster's gmsh 4.13.1. The
pilot saw CPU solves slowed several times in the first minutes of some jobs (cause unknown), so the budgets leave large margins (68 h and 22 h of solving; a
sample is not started if it would not finish in time; a resubmission computes only what is missing).
The spot checks run on BatchGPU only because those nodes were shown to have the memory (the levels 2n need up to
about 130 GB); the GPU is not used. Disk: about 10 GB in all (precheck needs 100 GB free).

## Files (bundle `transfer/lsd.tar.gz`, built by `transfer/build_lsd_bundle.sh`)
* `files/omar_pfem/verification_agent/round_lsd.py`, `files/omar_pfem/verification_agent/lsd_preregistration.json`
* `files/lsd_job.sh`, `files/lsds_job.sh`
* `go.sh`: new `lsd` command (fetch of the results); `status` counts lsd and lsds jobs
* `DEPS.md5`: md5 of 18 of the cluster files LSD imports or reads (the pilot's code as installed with LS fix 1; none
  changed since); a difference stops `check`
* `INFO.md5`: repository md5 of five more files LSD imports (`no_zoo.py`, `corners_ext.py`, `generic2d.py`,
  `remedy.py`, `singularity.py`). The cluster's copies may legitimately differ from the repository's, so `check` prints
  SAME or DIFFERENT for information only. What decides is the precheck of every job: it compares the source of the
  functions that make the stored boundary flags (`no_zoo.boundary_flags`, `no_zoo3d.node_flags`,
  `no_zoo3d.boundary_flags3d`, `general3d.General3D.facet_sets`) with the tested ones (plan key `function_source_md5`)
  and stops, naming the function, if one differs
* `lsd_setup.sh`: `check` (read-only) and `install`
No wheel: pyamg 5.4.0 is already in the cluster env omar (the pilot ran with it; corrected 31 Dec, first written as 5.4.1).

## Step 0: bring the bundle to the cluster
1. Download `lsd.tar.gz` from the chat.
2. Upload it in the portal: HPC Workspace > Files > Upload, into the home folder.

## Step 1 (read-only): check
In the DCV terminal:

    md5sum ~/lsd.tar.gz

The value must equal the md5 at the end of this file. Then extract (creates the new folder `~/lsd`, changes nothing
else) and check:

    cd ~ && tar xzf lsd.tar.gz && bash ~/lsd/lsd_setup.sh check

Expected output:
* `bundle md5: OK`;
* 18 lines `OK        omar_pfem/...`;
* 5 lines `SAME      omar_pfem/...` (section 2b; `DIFFERENT` there is information only, not a stop: send it anyway);
* 4 lines `new       ...`;
* `old version: OK (install replaces it, keeps ~/go.sh.before_lsd)`;
* `pyamg 5.4.0 gmsh 4.13.1` (the cluster's env omar has pyamg 5.4.0, the version the pilot ran with; corrected 31 Dec
  10:10 local time after the real check output: this line first said 5.4.1, the local version);
* last line `CHECK RESULT: OK`.

If a line of sections 1, 2 or 3 reads `DIFFERENT`, `MISSING` or `EXISTS, DIFFERENT`, or the last line is not
`CHECK RESULT: OK`: stop and send the output. (`DIFFERENT` in section 2b is information only: go on, and send the output.)

## Step 2 (Omar's OK: it changes files): install

    bash ~/lsd/lsd_setup.sh install

It copies the 4 new files into `~/OMAR_z/Practical_Examples`, replaces `~/go.sh` (old one kept as
`~/go.sh.before_lsd`) and runs the precheck on the login node (about 1 minute). Expected output:
* `CHECK RESULT: OK`, then 4 lines `copied ...` and `go.sh replaced (old: ~/go.sh.before_lsd)`;
* `precheck on <host>: CPU-AMG vs PARDISO <about 1e-13> -> OK`;
* `precheck LSD: boundary-flag functions identical to the tested ones (no_zoo.boundary_flags, ...)`; a line
  `PRECHECK FAILED: <function> on this cluster differs ...` stops (send it);
* `precheck LSD mesh at level 4 against the pilot (gmsh 4.13.1): T1 same (3015 vs 3015 unknowns...); C2 same (5316
  ...); C3 same (7098 ...); C4 same (20364 ...)`. "DIFFERENT" here is not a stop (it is recorded), but send it: it would
  mean this node meshes differently from the pilot's nodes;
* `precheck LSD: plan md5 <8 characters>, 48 data elements, 9 spot elements, disk free <...> GB`;
* the index map (`data 1: T1 ... chunk 0: test 0 .. test 9 (10)` ... `spot 9: C3_twisted_cuboid, test 2, levels 32 and
  64`) and the four submission lines of step 3;
* the md5 of the two job scripts (must equal those at the end of this file) and `INSTALL DONE`.

## Step 3 (Omar's OK: submissions): four bsub lines
From `~/OMAR_z/Practical_Examples`, in this order (the fourth waits until the first has ended):

    cd ~/OMAR_z/Practical_Examples

    bsub -J "lsdf[1,13,25]" -q Batch72 -R "select[hname!=makalu83 && hname!=makalu85 && hname!=makalu94 && hname!=makalu95] span[hosts=1] rusage[mem=64000]" -n 8 -W 72:00 -o lsd.%J.%I.out -e lsd.%J.%I.err < lsd_job.sh

    bsub -J "lsd[2-12,14-24,26-36]" -q Batch72 -R "select[hname!=makalu83 && hname!=makalu85 && hname!=makalu94 && hname!=makalu95] span[hosts=1] rusage[mem=64000]" -n 8 -W 72:00 -o lsd.%J.%I.out -e lsd.%J.%I.err < lsd_job.sh

    bsub -J "lsd[37-48]" -q Batch72 -R "select[hname!=makalu83 && hname!=makalu85 && hname!=makalu94 && hname!=makalu95] span[hosts=1] rusage[mem=96000]" -n 8 -W 72:00 -o lsd.%J.%I.out -e lsd.%J.%I.err < lsd_job.sh

    bsub -J "lsds[1-9]" -w "ended(lsdf)" -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "select[hname!=makalu83 && hname!=makalu85 && hname!=makalu94 && hname!=makalu95] span[hosts=1] rusage[mem=200000]" -n 8 -W 24:00 -o lsds.%J.%I.out -e lsds.%J.%I.err < lsds_job.sh

Each prints `Job <number> is submitted to queue <...>`. Send the four job numbers. `bjobs` shows the lsds elements
as PEND until the three lsdf elements have ended.

Submit the four lines together, in one sitting. If lsds ever has to be resubmitted after lsdf has long ended, use the
same fourth line without the `-w "ended(lsdf)"` part: LSF may refuse a dependency on a job it has already forgotten.

If `lsd[37-48]` (C4: 96 GB on Batch72, no precedent for that size) stays PEND for more than about 3 hours and
`bjobs -l <job number>` gives a memory or resource reason, send that output; nothing else is needed then.

## Step 4 (read-only): watch and fetch

    bash ~/go.sh status

shows the lsd and lsds jobs (the lsdf elements write lsd.* logs too); lines `lsd: ok=... FAILED=...` count finished
elements and failed samples; `PRECHECK_FAILED=<n> (jobs stopped by LSD's precheck)` counts the job logs whose
precheck failed (such a job did no work); `BUDGET=<n>` counts the job logs with a `BUDGET:` line (resubmit the line it
prints, after that job has ended) and `SKIPPED=<n>` the job logs with a sample skipped by the memory guard (lsds: a
spot check not started by its guards).

    bash ~/go.sh lsd

packs every JSON, a few surfaces, the spot-check maps and the job logs into `~/lsd_latest.tar.gz` (a few MB; the full
samples stay on the cluster) and prints `<n> sample files, <m> spot files, <k> job logs` and the md5. Then
`cp ~/lsd_latest.tar.gz ~/0_download/`, download it in the portal and attach it in the chat. The score and the
figures are made here from those files (`round_lsd score`, `round_figures lsd`).

## What a job's output looks like
`lsd.<job>.<i>.out`: the precheck lines, then `LSD data <i>: <body>, chunk <c> (test 0 .. test 9), level <n>, budget
68.0 h, memory limit 56.0 GB (84.0 GB for C4), host ..., plan md5 ...`, one line per sample (`test_000: 812,345 unknowns,
260 s (Newton 230 s, 1 load steps), peak 15.2 GB, min J 0.71 OK`; C4 adds `exact error 3.4e-05`), and
`JOB LSD data <i> ... finished: {'ok': 10, 'failed': 0, ...}` then `JOB lsd <i> DONE rc=0`.
A line starting `FAILED` is a sample that failed (recorded, the job goes on; an unexpected error is recorded with its
traceback). `BUDGET:` means the job stopped before a sample it could not finish in time: after that job has ended,
submit the single-index line printed at the end of the `BUDGET:` line (`bsub -J "lsd[<i>]" ...` with the body's own
memory; stored samples are kept). A memory or file error stops only the sample's attempt; after two attempts the
sample is recorded as failed.

## What was tested here, and what could not be
Tested in this container (4 CPUs, gmsh 5.0.0), in an isolated copy of the tree inside a fake cluster home, through
the same job scripts and file names at mesh level 4 (levels 8 for the spot checks), 6 samples per body: all 8 data
and 4 spot elements; a second run does no work; budget stop; the attempt limit (2) after kills; a job killed during a
sample and resumed; a skipped sample retried when the limit is higher; the spot check with and without the data file
(d equal to 1e-15); the score (including its refusal of files from another plan); `go.sh lsd` and `status`; the
figures; `lsd_setup.sh check` and `install` in a fake cluster home.
After the review team's findings (31 Dec), again in fresh isolated copies, with the cluster's gmsh 4.13.1 and
scikit-fem 12.0.2 first on the Python path: the precheck finds the level-4 meshes of all four bodies identical to the
pilot's (same unknowns and node checksums) and the boundary-flag functions identical; a changed
`no_zoo.boundary_flags` stops it, a change elsewhere in `no_zoo.py` does not; the residual check against the linearised
full-load right-hand side at levels 4 and 8 for all four bodies (ratios 7e-16 to 7e-13; C3's residual at zero
displacement was not finite in 7 of the 8 C3 cases, so C3 now has a real check); the job scripts in the submission order
(lsdf elements, spot checks reading the data files, the other elements, a second run doing no work), score and
figures; injected failures: an error after the setup (failed row with traceback, the job goes on), PyTorch "can't
allocate memory" and "No space left on device" (an attempt each, failed after two), a memory skip (no attempt used),
the BUDGET line, a refused peak reset (open markers, score note), spot attempts, the level-2n memory guard after its
setup, spot checks without a value listed in the figure; `go.sh status` (other rounds' lines unchanged) and `lsd`
(no temporary files packed); `lsd_setup.sh check` and `install` with a test build of the bundle.
After the tester's findings (31 Dec), with the bundle whose md5 is at the end of this file: three C4 samples at level 8
in one data job start from 0.29, 0.43 and 0.42 GB of resident memory (malloc_trim; before: 0.29, 1.09 and 1.54 GB,
with the same peaks of 2.8-3.2 GB); a memory-skipped sample is solved by a later job when that job's resident memory
plus the sample's own increment fits the limit, and stays skipped (line `SKIPPED (still: ...)`) when it does not;
`lsd_setup.sh check` ends with exit status 1 on STOP and 0 on OK; `go.sh status` counts the BUDGET and SKIPPED logs;
check, install (disk guard lowered in a copy of the bundle: this container has 25 GB free) and the job scripts in the
submission order, with a second run writing no file.
Not testable here: the cluster's levels (memory and time at 0.07-2.7 million unknowns: the guards use the pilot's
measurements), Batch72 node memory (64 and 96 GB requests; Batch72 ran 64 GB 3D data jobs before), BatchGPU memory for
the spot checks (as the pilot), LSF's handling of `-w "ended(lsdf)"` and of the index list `[1,13,25]`.

## md5 (filled in when the bundle is built)
* `lsd.tar.gz`: `b444c3c02a85b25c9ec507c307bdf67d` (23,935 bytes)
* `lsd_job.sh`: `fa05422b445c414a0189f29b74624ac7`
* `lsds_job.sh`: `0b2d86d06b51798cf635dced40f33dd1`
* `lsd_preregistration.json` (plan): `6b896dbc85d5c3b1a59cea08771fea42`
* `round_lsd.py`: `fd66ece9ec0cd8253cfe7c5906a6d632`
* `go.sh` (new): `e629ec2ce78d347b83e1e63db56222f5`
