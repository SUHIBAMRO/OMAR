# Round LP: robust load path for the 918 classes excluded in round NB (26 Dec 2026)

Why: round NB generated 5,000 classes and excluded 918 (705 'J <= 0' in the load path, 113 Newton not converged,
100 no verified reference). The memory results therefore cover only the classes the fixed 64-step solver can do.
Round LP solves the same discrete problems with a robust load path (Newton with det F > 0 + Armijo line search,
adaptive load increments 1/4 .. 1/4096, inertia of the tangent after every increment) and classifies each class as
recovered / limited (stability lost or limit point, with the load fraction) / no_reference / timeout. Pre-registered
in `lp_preregistration.json` (frozen 2026-12-26 11:23:59Z, amendments listed in the file). CPU only, no GPU.

Bundle: `transfer/round_LP.tar.gz` at commit `fb33fee6dee215c5db3b145c724defd390e3a872`

| file | md5 |
|---|---|
| round_LP.tar.gz | 39abbf709847fc8c21ffc735be9bf209 |
| go.sh (adds lp/st to status and fetch) | 6715c8a60f6981bb0ba3d23883042f8e |
| lp_job.sh | 1c407ae6d527db3902e734710e203cd2 |
| round_lp.py | 47e96d8334042de601c6e6b740cccf26 |
| robust_load_path.py | 32324470890ecd8f43b077fc47722de4 |
| round_lp_score.py | c2372b2b9c9a07ec5d786194459aac74 |
| lp_preregistration.json | f3edf9828567e672170ba4fd4fbdbc69 |

The bundle adds 4 new files and the job script; it overwrites no file that the running NB/VB/BSA jobs use.

## Steps

1. PowerShell:
   `Invoke-WebRequest https://github.com/suhibamro/omar/raw/fb33fee6dee215c5db3b145c724defd390e3a872/transfer/round_LP.tar.gz -OutFile $HOME\Downloads\round_LP.tar.gz`
   `Invoke-WebRequest https://github.com/suhibamro/omar/raw/fb33fee6dee215c5db3b145c724defd390e3a872/transfer/go.sh -OutFile $HOME\Downloads\go.sh`
   `(Get-FileHash $HOME\Downloads\round_LP.tar.gz -Algorithm MD5).Hash` -> 39ABBF709847FC8C21FFC735BE9BF209
   `(Get-FileHash $HOME\Downloads\go.sh -Algorithm MD5).Hash` -> 6715C8A60F6981BB0BA3D23883042F8E
   `scp -O $HOME\Downloads\round_LP.tar.gz $HOME\Downloads\go.sh gole3157@cslogin.tu-ilmenau.de:~/`
2. Cluster (unpack + check; read-only otherwise):
   `cd ~/OMAR_z && tar xzf ~/round_LP.tar.gz && md5sum Practical_Examples/lp_job.sh Practical_Examples/omar_pfem/verification_agent/round_lp.py ~/go.sh`
   -> 1c407ae6..., 47e96d83..., 6715c8a6...
   `cd ~/OMAR_z/Practical_Examples/omar_pfem/verification_agent && md5sum class_generator.py dataset_platform.py geometry2d.py gpu_fem_assessment.py no_data.py pipeline2d_nh.py materials2d.py kinn.py pipeline2d.py remedy.py corners_ext.py | cut -c1-8 | tr '\n' ' '`
   -> must print `24a11aa0 7df63532 d5992b42 d17e7aac b3238b35 ee8cfbf5 26664fde 46ba6c90 943b3734 6c7a361f 2674d727`.
   If any value differs: do not submit; send me the line (the job would stop at once with
   "STOP: shared modules differ from the tested ones", so nothing wrong would be computed, but nothing would run).
3. (after Omar's OK) submit, one line:
   `cd ~/OMAR_z/Practical_Examples && bsub -J "lp[1-188]" -q Batch72 -Q "EXCLUDE(3)" -R "select[hname!=makalu85] span[hosts=1] rusage[mem=16000]" -n 4 -W 72:00 -o lp.%J.%I.out -e lp.%J.%I.err < lp_job.sh`
   Expected in lp.<id>.<i>.out after a minute: `host ...; set excluded, task <i-1>/184: 5 classes; robust_load_path
   4840520d57a4; budget per class 200.0 min` (elements 185-188: `set control, task <i-185>/4: 5 classes`), then per
   class lines like `X1168_generated uniform n=16: failed points 0, worst 0.0057` and
   `X1168_generated: limited in 576 s`; at the end `DONE` and `JOB lp[<i>] DONE rc=0`.
4. Status: `bash ~/go.sh status` (new line `lp: ok=... files=...`). Results: `bash ~/go.sh fetch` (now includes
   `lp_runs/`), then scp as usual. Scoring is local: `python -m omar_pfem.verification_agent.round_lp score`.

## Size and limits (worst case, not the mean)
- 188 array elements (<= 200), each 4 slots: 3 spawned workers + an idle main process, 1 thread each.
- A class that reaches 200 min of wall time is stopped and recorded as 'timeout' (its workers are killed).
  Worst element: 5 classes x 200 min x 3 workers = 3,000 CPU-min < 4,320 (Batch72); wall <= 1,000 min < 72 h.
- Measured locally (4 cores shared by 11 processes, so 2-3 times slower than a dedicated node): X1168 576 s
  (4 candidates, limited at graded 32); X1349 more than 63 min without finishing (stopped at graded 32 to free the
  machine); single solves up to 188 s at graded level 64.
- Memory: up to 1.25 GB per worker measured (graded level 64) -> about 5 GB per element, 16 GB requested.
- Disk: about 50 KB per class -> about 50 MB.
- Resumable: a class with `lp_runs/<class>.json` is skipped; resubmitting an element only does the missing classes.

## Tested locally (isolated copy of the tree, same entry points)
- `lp_job.sh` through bash with a stand-in conda and ~/OMAR_z: element 185 -> control task 0/4, 5 classes; element
  184 -> excluded task 183/184, 4 classes; element 189 -> `FAILED: array index 189 outside 1-188`, exit 1; no
  LSB_JOBINDEX -> exit 1; gmsh made unimportable -> `PRECHECK FAILED on ...`, exit 3.
- Index mapping: the 184 tasks cover the 918 classes exactly once (4-5 each); the 4 control tasks the 20 classes.
- Timeout path: `run --budget-min 0.4` on 3 classes -> 3 'timeout' records, workers killed (no process left).
- Output identity: the changed pilot (budget, submit/wait instead of map) on X1168 gives the same outcome, the same
  candidates and the same 40 point records as the first run (only the seconds differ).
- Robust solver: inertia routine checked on matrices with known negative eigenvalue counts (0/4/8/10/13 exact).

## Not testable here, and how it is guarded
- Cluster versions of the 11 shared modules: md5 check in step 2 and again at the start of every element.
- gmsh/libGLU on the node: precheck, exit 3, LSF requeues the element on another host (EXCLUDE(3)).
- Different floating-point libraries on the node: each class records its host and the solver's sha256; the scoring
  reports per-class outcomes, and the 20 control classes (verified in NB) must reproduce their NB reference (LP1).
- A node killed mid-class: the class has no file and is redone when the element is resubmitted.
