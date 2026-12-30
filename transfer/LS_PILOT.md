# Round LS pilot: guide (prepared 30 Dec 2026; nothing submitted)

## What it is
The first cluster step of the large-scale study (3D, decided by Omar on 30 Dec: "full version", "3D bodies", "paper
waits"). Finite elements only, no neural operator yet. Six LSF array elements, one per 3D body (T1, C2, C3, C4, C5,
C6). Each element solves its body at one sample on the mesh ladder 4, 6, 8, 12, 16, 24, 32, 48, 64 until its time or
memory budget is used up. At every level it records:
* CPU time and memory (Newton with algebraic multigrid);
* GPU time and memory (Newton with cuDSS, as long as the GPU fits);
* the difference to the coarser levels, d(n/2, n), the criterion of the 2D platform being 1e-4;
* for C4, the exact error as well.

The result fixes how many unknowns a verified 3D reference needs and how long one sample takes. That decides the size
of the LS data set, pre-registered separately before any data are generated.

Pre-registration: `ls_pilot_preregistration.json`, frozen 30 Dec 00:22 UTC (commit 626ae2ab), before any pilot result.
Amendment 1 (01:11 UTC, before any cluster result) records the changes made after the local dry run and adds LSP10.

## Files (bundle `transfer/ls_pilot.tar.gz`, built by `transfer/build_ls_pilot_bundle.sh`)
* `files/omar_pfem/verification_agent/`: `round_ls.py`, `ls_solver.py`, `ls_compare.py`,
  `ls_pilot_preregistration.json`
* `files/ls_job.sh`
* `go.sh`: new `ls` command; `status` counts ls jobs; `fetch` includes the ls JSON files
* `wheels/pyamg-5.4.1-cp312-...whl`: the cluster has no internet. Tested locally with Python 3.12, NumPy 2.0.2 and
  SciPy 1.16.3, the cluster's versions. It needs glibc <= 2.14 and GLIBCXX <= 3.4.21; Rocky 8.10 has 2.28.
* `DEPS.md5`: md5 of the 14 cluster files the pilot imports or reads. They must be identical to the tested ones.
* `ls_setup.sh`: `check` (read-only) and `install`.

md5 values of the tarball and of `ls_job.sh`: see the end of this file (filled in when the bundle is built).

## Step 0: bring the bundle to the cluster
1. Download `ls_pilot.tar.gz` from the chat.
2. Upload it in the portal: HPC Workspace > Files > Upload, into the home folder.

## Step 1 (read-only): check
In the DCV terminal:

    md5sum ~/ls_pilot.tar.gz

The value must equal the md5 at the end of this file. Then extract (this creates the new folder `~/ls_pilot` and
changes nothing else) and run the check:

    cd ~ && tar xzf ls_pilot.tar.gz && bash ~/ls_pilot/ls_setup.sh check

Expected output:
* `bundle md5: OK`;
* 14 lines `OK        omar_pfem/...`;
* 5 lines `new       ...`;
* a line on `~/go.sh`;
* `python 3.12.x numpy 2.0.2 scipy 1.16.3`;
* `pyamg not installed yet`;
* last line `CHECK RESULT: OK`.

If any line reads `DIFFERENT`, `MISSING` or `EXISTS, DIFFERENT`: stop and send the output.

## Step 2 (Omar's OK: it changes files): install

    bash ~/ls_pilot/ls_setup.sh install

What it does:
* copies the 5 new files into `~/OMAR_z/Practical_Examples` (none of them exists there);
* replaces `~/go.sh` and keeps the old one as `~/go.sh.before_ls`;
* installs pyamg 5.4.1 into env `omar` from the wheel;
* runs the CPU precheck on the desktop node.

Expected output:
* `CHECK RESULT: OK`;
* 5 lines `copied ...`;
* `go.sh replaced`;
* `pyamg 5.4.1`;
* `precheck on makalu55: CPU-AMG vs PARDISO 6.0e-14 -> OK` (about 1e-13 or smaller);
* the `ls_job.sh md5` line;
* `INSTALL DONE`.

If the precheck fails on the desktop node only because `gmsh` cannot load there (libGLU), the GPU nodes are not
affected, because the job runs its own precheck there. Send the output either way.

## Step 3 (Omar's OK): submit
In the DCV terminal (one line; the md5 guard refuses to submit a changed job script):

    cd ~/OMAR_z/Practical_Examples && [ "$(md5sum ls_job.sh | cut -c1-8)" = "f9cdafaf" ] && bsub -J "ls[1-6]" -gpu "num=1:mode=exclusive_process" -q BatchGPU -Q "EXCLUDE(3)" -R "select[hname!=makalu85 && hname!=makalu94 && hname!=makalu95] span[hosts=1] rusage[mem=200000]" -n 8 -W 24:00 -o ls.%J.%I.out -e ls.%J.%I.err < ls_job.sh || echo "STOP: nothing submitted"

Expected output: `Job <id> is submitted to queue <BatchGPU>.`

Why these settings:
* Hosts 85 and 94 have no usable CUDA; 95 lacks libGLU for gmsh.
* 200 GB per element: the solver stops a level whose predicted peak exceeds 150 GB. The margin exists because LSF
  killed NB elements on 27 Dec at sampled memory far below their request.
* `-n 8`: CPU threads for the assembly.
* Exit 3 (no CUDA, or the GPU check failed on that host) requeues the element on another host.

Note 30 Dec 11:00: element 5 started on makalu83, the host where four NB elements hung as "ghosts" on 26 Dec (LSF could
not reach it, no output for 84 h). That host was not in the exclusion list: an omission. Watch `ls.4100175.5.out`. If it
writes nothing, kill and resubmit element 5 only, with Omar's OK, adding `hname!=makalu83` to the select string:
`bkill "4100175[5]"`, then the same bsub line with `-J "ls[5]"`. The run resumes from what is stored.

## Step 4: while it runs
    bash ~/go.sh status

This prints a line `ls: ok=... files=... FAILED=... Traceback=...`. Each element uses at most about 20 h of solving.
It may stay pending a while: it needs one GPU and 200 GB on one host. The log `ls.<job>.<i>.out` shows one line per
level, for example:

    level 16: 571,000 unknowns, CPU ... s (...), peak ... GB, GPU ... s (ok, ... GB, diff ...), d(8,16) = ...

## Step 5: results
When `bjobs` shows no ls element left:

    bash ~/go.sh ls

This writes `~/ls_latest.tar.gz`: all JSON files, figure data, GPU logs and job logs. It does not include the full
solutions `level_<n>.npz`. Then:
1. `cp ~/ls_latest.tar.gz ~/0_download/`;
2. download it in the portal;
3. upload it in the chat.

Locally, after the fetch:
* `python -m omar_pfem.verification_agent.round_ls score`;
* `python -m omar_pfem.verification_agent.round_figures ls`.

## Tested locally (30 Dec)
* Solver: Newton-AMG against the 3D solver (PARDISO) at level 4 on C5, C6 and C2: 2e-16, 6e-13, 6e-14.
* Chunked tangent: bitwise equal to the original. CSR pattern: equal to the COO-to-CSR matrix to 3e-16.
* Load-step predictor: C3 takes 1 load step instead of 8, with the same solution to 2e-13.
* Comparison tool:
  * identical meshes 5e-15, interpolation order 2.9 (P2: 3);
  * the prefilter gives identical d values on three bodies, 2.7-4.2 times faster;
  * on C4, against the exact solution: d(4,8) = 7.58e-3 vs e(4) = 6.81e-3, d(6,12) = 2.77e-3 vs e(6) = 2.50e-3.
* Full dry run in an isolated tree (levels 4-8, all six bodies, through `python -m ... pilot <i>`): all rc 0.
* `ls_job.sh` end to end, in a fake home with stubbed conda and nvidia-smi:
  * without CUDA: exit 3 and the PRECHECK FAILED line;
  * with a GPU stub (the cuDSS call replaced by the CPU direct solver): precheck OK, levels solved, the GPU path's
    control flow checked (inverted starts skipped, a non-finite residual raises and the next load-step count is
    tried), agreement 3e-14, nvidia-smi log written and its process ended with the job;
  * resume: a second run does no work and leaves the files unchanged (md5);
  * memory guard stops a level; time guard stops a level;
  * a mesh that differs from the stored one is solved again, with no stop;
  * all writes are atomic (no cut-off file after a kill).
* Score and figures from the dry-run results: 15 figures drawn and looked at.

## Not testable locally, and how it is guarded
| Risk | Guard |
|---|---|
| cuDSS at large sizes (out of memory, errors) | any GPU failure is recorded in the level JSON; the GPU is switched off for the larger levels; the CPU ladder goes on |
| A host with a broken GPU, CUDA or cuDSS | precheck GPU solve on C2 against the CPU one; exit 3 requeues the element elsewhere |
| LSF memory kill below the request | stop at 150 GB predicted against 200 GB requested; the prediction uses the marginal memory per unknown of the last two levels (x 1.25) |
| A level taking longer than predicted, hitting the 24 h wall limit | earlier levels are saved; a resubmission resumes (resumable) |
| gmsh meshing time at millions of nodes; /tmp space for the .msh file (~0.5 GB at the largest level) | setup failures are recorded in `stop_<n>.json` and the ladder stops cleanly |
| A different gmsh mesh on another host after a resubmission | that level is solved again (checksum) |
| pyamg on the compute nodes | the job's precheck imports pyamg and compares AMG with PARDISO (exit 1: STOP) |

## Bundle (filled in by the build)
* `ls_pilot.tar.gz`: 2,397,867 bytes, md5 `823031ca31722e72fccda06384744898` (built 30 Dec 01:24 UTC).
* `ls_job.sh`: md5 `f9cdafaf6aea13ace7cd8d9cf561fc05` (the bsub guard checks the first 8 characters `f9cdafaf`).
* Install test in a fake cluster home (the old go.sh, the 14 dependencies, no LS files):
  * `check`: CHECK RESULT OK;
  * one changed dependency: STOP, nothing copied;
  * `install`: 5 files copied, go.sh replaced with a backup, precheck 6.0e-14 OK.
* The bsub line under `bash -i -H` with a stub bsub: the 18 arguments intact, stdin md5 `f9cdafaf`; with a changed
  job script: `STOP: nothing submitted`.
* `go.sh ls` on dry-run results: JSON files, surfaces, display, GPU log and job logs packed with relative paths, no
  `level_<n>.npz`; `go.sh status` prints the ls line.

## Fix 1 (30 Dec, amendment 2): T1 levels 24-64 were copies of level 16
Found from the first cluster logs. Element 1 (T1) ended after 302 s with rc 0. Locally, T1 level 24 had the same
106,080 unknowns as level 16, with d(16,24) = 3e-16. The cause: geometry3d's guards for the 15 GB machine (450,000
unknowns; 13 GB estimated for the direct solver) raise MemoryError, geometry3d.solve turns that into a "failed" row, and
setup_of handed back the previous level's setup. The general3d bodies C2-C6 have no such guard and are not affected:
their read-back checksums at levels 4-8 are identical with the fixed code.

The fix touches round_ls.py and the pre-registration only:
* the two local limits are lifted, because the pilot has its own memory guard;
* a setup must be new, and a level with no more unknowns than the one before it stops the ladder;
* on resume, such a stored level is solved again after the guard, and its old files are kept as `superseded_*`;
* score and figures leave such levels out.

Tested locally:
* T1 level 24: 333,525 unknowns, d(16,24) = 1.6e-4;
* a planted stale level 32 is left out of the score, then moved aside and stopped by the memory guard;
* a setup that returns a coarser mesh stops the ladder;
* a refusal by geometry3d's own guard stops the ladder with a clear message;
* read-back of all six bodies is identical;
* precheck 6.0e-14; score and figures rc 0;
* `fix_setup.sh` check / install / repeat / STOP in a fake cluster home;
* the bsub line below with a stub bsub (18 arguments intact, guards refuse a changed job script or an unfixed round_ls.py).

Bundle `transfer/ls_fix1.tar.gz`: 15,881 bytes, md5 `6e0392c26de5b219e065fca261925591`. round_ls.py after the fix: md5
`c8a692fb2a7150ae435efeee9863364c`.

Steps (DCV terminal):
1. Upload the bundle (portal Files, into `0_download`), then:

       md5sum ~/0_download/ls_fix1.tar.gz

2. Read-only check:

       cd ~ && tar xzf ~/0_download/ls_fix1.tar.gz && bash ~/ls_fix1/fix_setup.sh check

3. With Omar's OK, install. Old files are kept as `*.before_fix1`; a T1 level-4 test runs on this node.

       bash ~/ls_fix1/fix_setup.sh install

4. With Omar's OK, kill the ghost element 5:

       bkill "4100175[5]"

5. With Omar's OK, resubmit elements 1 and 5 together (makalu83 excluded; guards on both md5 values):

       cd ~/OMAR_z/Practical_Examples && [ "$(md5sum ls_job.sh | cut -c1-8)" = "f9cdafaf" ] && [ "$(md5sum omar_pfem/verification_agent/round_ls.py | cut -c1-8)" = "c8a692fb" ] && bsub -J "ls[1,5]" -gpu "num=1:mode=exclusive_process" -q BatchGPU -Q "EXCLUDE(3)" -R "select[hname!=makalu83 && hname!=makalu85 && hname!=makalu94 && hname!=makalu95] span[hosts=1] rusage[mem=200000]" -n 8 -W 24:00 -o ls.%J.%I.out -e ls.%J.%I.err < ls_job.sh || echo "STOP: nothing submitted"

The running elements 2, 3, 4 and 6 keep the old round_ls.py, which Python read at their start. Their results are the
same, because their bodies take the general3d path.
