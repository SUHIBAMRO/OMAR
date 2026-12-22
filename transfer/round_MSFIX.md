# Round MS fix: rerun of MS_X077_* and MS_X105_* (22 Dec 2026, post hoc)

**Cause.** In msdata (job 3731995) every sample of MS_X077_smooth/steep and MS_X105_smooth/steep was excluded with
"Newton iteration didn't converge up to TOL=1e-12". The error comes from skfem's isoparametric inverse
mapping while building the facet quadrature for the manufactured tractions: on graded P2 meshes the corner
elements are about 2e-4 wide at coordinates of order 10, and round-off alone keeps the Newton step above the
absolute tolerance 1e-12. The operator tasks (ms 3731996) then failed on these classes (no training data).
The other 28 classes are unaffected (the pre-registered minimum is 24 usable classes).

**Fix.** `round_ms._facet_basis`: skfem's default first; only if it does not terminate, the same mapping with
tolerance 1e-9 in reference coordinates (far below the quadrature error). Samples that worked before are
unchanged. Tested locally on MS_X077_smooth/steep and MS_X105_steep at the reference level (converged, errors
against the exact field 3e-6 to 1.1e-5 in L2).

**Labelled post hoc.** The hypotheses and thresholds of ms_preregistration.json are not changed. Round MS is
scored first on the 28 classes of the original run; the score with the 4 rerun classes is reported
separately.

## Steps (bundle `transfer/round_MSFIX.tar.gz`, md5 524b8b80fd9f30536963e5fba9baf65c)

1. Download: https://github.com/suhibamro/omar/raw/claude/claude-code-question-d307wp/transfer/round_MSFIX.tar.gz
2. `scp -O $HOME\Downloads\round_MSFIX.tar.gz gole3157@cslogin.tu-ilmenau.de:~/`
3. On the cluster (one line: check, unpack, remove the empty data of the 4 classes, submit):

       md5sum ~/round_MSFIX.tar.gz && cd ~/OMAR_z && tar xzf ~/round_MSFIX.tar.gz && cd Practical_Examples/omar_pfem/verification_agent && for c in MS_X077_smooth MS_X077_steep MS_X105_smooth MS_X105_steep; do rm -f no_runs/$c/test.npz no_runs/$c/train.npz ms_runs/$c/manifest.json ms_runs/$c/fem_coarse.json; done && cd ~/OMAR_z/Practical_Examples && bsub -J "msfix[17-18,23-24]" -q Batch72 -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 72:00 -o msfix.%J.%I.out -e msfix.%J.%I.err < ms_data_job.sh && bsub -J "ms2[5-6]" -w "ended(msfix)" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu91 makalu94 makalu96" -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o ms2.%J.%I.out -e ms2.%J.%I.err < ms_job.sh

   The array index of msfix is the class index in ms_preregistration.json (17, 18, 23, 24). ms tasks 5 and 6
   hold these classes; their other classes are already finished and are skipped (resumable).

4. Duration: about 1 hour for msfix, then about 2-3 hours for ms2.

## Retrieval

    cd ~/OMAR_z/Practical_Examples/omar_pfem/verification_agent && tar czf ~/msfix_results.tar.gz ms_runs/MS_X077_*/*.json ms_runs/MS_X105_*/*.json && md5sum ~/msfix_results.tar.gz
