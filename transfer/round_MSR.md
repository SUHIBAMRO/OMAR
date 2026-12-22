# Round MS-R: corrected rerun of rounds MS (2D) and MS3 (3D) (22 Dec 2026, post hoc)

Replaces round_MSFIX (kill its jobs first, step 3a).

**Why.** Two numerical problems were found in the first runs (scored as pre-registered; those scores stay):

1. *Facet mapping (2D).* skfem's inverse isoparametric mapping did not terminate on the corner elements of
   graded P2 meshes (absolute tolerance 1e-12 below round-off). It removed every sample of 4 classes and part
   of the samples of 6 more. Fix: skfem's default first, tolerance 1e-9 only where the default fails.
2. *Load path (2D and 3D).* Applying the manufactured load in steps from the undeformed state sometimes ends on
   a different discrete equilibrium (J > 0 everywhere, relative error 0.6 against the exact field at the 3D
   reference level, up to 200 at coarse 2D levels) or fails half way, although the manufactured fields are mild
   (peak strain <= 0.1, min J >= 0.8). This caused the 3D exclusions (up to 31 of 120 samples) and the coarse-FEM
   outliers. Fix: Newton at the full load starting from the interpolant of the exact field (2D: with
   backtracking on J > 0); the load path stays as the fallback. Tested: where both converge to the same
   equilibrium the results agree to 1e-15 (T1 level 8, C6 level 8, T1 level 4); every failed or wrong-branch
   sample tried converged (T1 train 1 / test 15, C6 train 7 / test 18, C5 test 13 in 3D; C, Cmr, F at coarse
   levels in 2D). The 3D solvers get an opt-in attribute (`mms_start`), default unchanged.

**Post hoc.** Hypotheses and thresholds of ms_preregistration.json and ms3_preregistration.json are unchanged.
The rerun is scored with the same code and reported next to the first-run scores, labelled post hoc.

**Clean-room test.** Bundle code is byte-identical to the versions run in a clean copy (code only + class
specifications): MS_X077_smooth 3/3 + 3/3 samples (every sample failed before), coarse levels 2 and 4 by the
exact start; MS3_T1_smooth 3/3 + 3/3, reference errors 3e-4 to 1.9e-3 (L2).

## Steps (bundle `transfer/round_MSR.tar.gz`, md5 77db1025f5b8cd0d4c239250990d4008)

1. Download: https://github.com/suhibamro/omar/raw/claude/claude-code-question-d307wp/transfer/round_MSR.tar.gz
2. `scp -O $HOME\Downloads\round_MSR.tar.gz gole3157@cslogin.tu-ilmenau.de:~/`
3. On the cluster:

   a. stop the round_MSFIX jobs: `bkill 3732889 3732890`

   b. one line: check, unpack, move the first runs aside (`msr_prepare.sh`, nothing deleted), submit:

       md5sum ~/round_MSR.tar.gz && cd ~/OMAR_z && tar xzf ~/round_MSR.tar.gz && cd Practical_Examples && bash msr_prepare.sh && bsub -J "msdataR[1-32]%16" -q Batch72 -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 72:00 -o msdataR.%J.%I.out -e msdataR.%J.%I.err < ms_data_job.sh && bsub -J "msR[1-6]" -w "ended(msdataR)" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu91 makalu94 makalu96" -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o msR.%J.%I.out -e msR.%J.%I.err < ms_job.sh && bsub -J "ms3dataR[1-12]" -q Batch72 -R "span[hosts=1] rusage[mem=64000]" -n 8 -W 72:00 -o ms3dataR.%J.%I.out -e ms3dataR.%J.%I.err < ms3_data_job.sh && bsub -J "ms3R[1-6]" -w "ended(ms3dataR)" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu91 makalu94 makalu96" -R "span[hosts=1] rusage[mem=48000]" -n 4 -W 24:00 -o ms3R.%J.%I.out -e ms3R.%J.%I.err < ms3_job.sh

   Expected: the md5 line, "first runs moved to run1_ms_22dec:" with its listing, and 4 "Job <...> is submitted".

4. Duration: data about 1 hour per 2D class (16 at a time) and less than before in 3D (the exact start needs
   3 Newton iterations instead of up to 64 load steps); then about 3-4 hours per GPU task.

## Checks and retrieval (when bjobs shows none of these jobs)

    cd ~/OMAR_z/Practical_Examples && for p in msdataR msR ms3dataR ms3R; do echo "$p: ok=$(grep -l 'Successfully completed' $p.*.out | wc -l) files=$(ls $p.*.out | wc -l) FAILED=$(grep -c '^FAILED' $p.*.out | awk -F: '{s+=$NF} END{print s}') Traceback=$(cat $p.*.err 2>/dev/null | grep -c Traceback)"; done

    cd ~/OMAR_z/Practical_Examples/omar_pfem/verification_agent && tar czf ~/round_MSR_results.tar.gz ms_runs/*/*.json ms3_runs/*/*.json && md5sum ~/round_MSR_results.tar.gz
