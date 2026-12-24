# round_KNB2: fix for the knb job (memory part of round NB)

## What happened
Job knb 3735876 stopped after 873 s with
`STOP: 8 classes have no fem record after the build`.
This is the consistency check in round_knb.py. It stopped the job before the experiment, so no wrong result was written.

Cause: the 8 hand-made classes are always in `knowledge.all_classes()`:
class_A, B_nh_cook, C_nh_l_bracket, D_nh_two_holes, E_nh_square_hole, F_nh_notched_bar, G_nh_stepped_plate and H_nh_beam_hole.
Their coarse-FEM files `no_runs/<class>/qoi_fem_coarse.json` and `fem_coarse_cpu.json` exist in the repository (commit 6c4a04e) but were never sent to the cluster.
Generated classes are listed only when that file exists, so these 8 are the only ones that can be missing.
That also explains why the count is exactly 8.

The pre-registered experiment (nb_preregistration.json) needs these records: the improved agents use the memory and calibration of the hand-made classes.
The fix is therefore to send the 16 files, not to relax the check.
No code changes. round_knb.py, knowledge.py and knb_job.sh are unchanged.

## Bundle
| file | md5 |
|---|---|
| round_KNB2.tar.gz (250,724 bytes, 17 entries) | 550464e433640941f17ddfeef1cdb520 |

The bundle contains the 16 files plus `knb2_md5.txt`, which lists their md5s for `md5sum -c`.

## Tested locally (isolated copy of the tree, same entry point as the job)
1. Without the 16 files, the smoke test (`round_knb run --workers 4 --max-classes 60 --last 1170 --tag smoke --expected-new -1`) stops with the cluster's message: `STOP: 8 classes have no fem record after the build`.
2. After `tar xzf round_KNB2.tar.gz` in the tree root, `md5sum -c` reports 16 OK. The same command then runs through: 13 classes, 156 decisions, DONE. The feature cache was reused, so the run took 3.6 s.
3. A second run reports `ALREADY DONE`, so the job is resumable.

On the cluster, the feature cache `knb_features.json` from job 3735876 is kept, so the features are not computed again.
The build and the experiment on 4,082 classes remain, estimated at 4-20 h.
The job asks for 72 h (Batch72).

## Commands
1. Laptop (PowerShell):
   `Invoke-WebRequest https://github.com/suhibamro/omar/raw/<COMMIT>/transfer/round_KNB2.tar.gz -OutFile round_KNB2.tar.gz`
   `Get-FileHash round_KNB2.tar.gz -Algorithm MD5`
   `scp -O round_KNB2.tar.gz gole3157@cslogin.tu-ilmenau.de:~/`
2. Cluster:
   `cd ~/OMAR_z && tar xzf ~/round_KNB2.tar.gz && md5sum -c Practical_Examples/omar_pfem/verification_agent/knb2_md5.txt | grep -c ": OK"`
   The output must be `16`.
3. Only after Omar's OK, submit the same command as before:
   `cd ~/OMAR_z/Practical_Examples && bsub -J knb -q Batch72 -Q "EXCLUDE(3)" -R "span[hosts=1] rusage[mem=16000]" -n 8 -W 72:00 -o knb.%J.out -e knb.%J.err < knb_job.sh`

## Expected output
`knb.<id>.out` should show:
- `... classes with data, of them 4082 in X1157-X6156`
- `features: ... 0 to compute` (all cached)
- `serial check of 3 classes: identical`
- `build ... s`
- `experiment ... s: 4082 classes, 48984 decisions`
- `DONE`

The result file is `knowledge_experiment_nb.json` in `verification_agent/`; `bash ~/go.sh fetch` collects it.
