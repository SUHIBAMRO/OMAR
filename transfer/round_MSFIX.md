# Round MS fix: rerun of the 10 classes hit by the facet-mapping error (22 Dec 2026, post hoc)

**Cause.** In msdata (job 3731995) every sample of MS_X077_smooth/steep and MS_X105_smooth/steep was excluded with
"Newton iteration didn't converge up to TOL=1e-12". The error comes from skfem's isoparametric inverse
mapping while building the facet quadrature for the manufactured tractions: on graded P2 meshes the corner
elements are about 2e-4 wide at coordinates of order 10, and round-off alone keeps the Newton step above the
absolute tolerance 1e-12. The operator tasks (ms 3731996) then failed on these classes (no training data).
The same error removed part of the samples of six more classes, selectively by geometry: MS_D_smooth/steep
(13 of 120 each), MS_H_smooth/steep (61 and 63 of 120) and MS_X085_smooth/steep (92 and 80 of 120). These
classes were trained and scored on the remaining samples. All 10 classes are rerun; the first-run files are
kept (moved, not deleted). The other 22 classes are unaffected.

**Fix.** `round_ms._facet_basis`: skfem's default first; only if it does not terminate, the same mapping with
tolerance 1e-9 in reference coordinates (far below the quadrature error). Samples that worked before are
unchanged. Tested locally on MS_X077_smooth/steep and MS_X105_steep at the reference level (converged, errors
against the exact field 3e-6 to 1.1e-5 in L2).

**Labelled post hoc.** The hypotheses and thresholds of ms_preregistration.json are not changed. Round MS is
scored first on the 28 usable classes of the original run (pre-registered minimum 24); the score with the
10 rerun classes is reported separately as post hoc.

## Steps (bundle `transfer/round_MSFIX.tar.gz`, md5 524b8b80fd9f30536963e5fba9baf65c)

1. Download: https://github.com/suhibamro/omar/raw/claude/claude-code-question-d307wp/transfer/round_MSFIX.tar.gz
2. `scp -O $HOME\Downloads\round_MSFIX.tar.gz gole3157@cslogin.tu-ilmenau.de:~/`
3. On the cluster (one line: check, unpack, move the first-run data of the 10 classes aside, submit):

       md5sum ~/round_MSFIX.tar.gz && cd ~/OMAR_z && tar xzf ~/round_MSFIX.tar.gz && cd Practical_Examples/omar_pfem/verification_agent && mkdir -p ms_runs_firstrun && for c in MS_D_smooth MS_D_steep MS_H_smooth MS_H_steep MS_X077_smooth MS_X077_steep MS_X085_smooth MS_X085_steep MS_X105_smooth MS_X105_steep; do mv ms_runs/$c ms_runs_firstrun/ && mkdir -p no_runs_firstrun/$c && mv no_runs/$c/*.npz no_runs_firstrun/$c/; done && cd ~/OMAR_z/Practical_Examples && bsub -J "msfix[7-8,15-20,23-24]" -q Batch72 -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 72:00 -o msfix.%J.%I.out -e msfix.%J.%I.err < ms_data_job.sh && bsub -J "ms2[1-6]" -w "ended(msfix)" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu91 makalu94 makalu96" -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o ms2.%J.%I.out -e ms2.%J.%I.err < ms_job.sh

   The array index of msfix is the class index in ms_preregistration.json (7, 8, 15-20, 23, 24). Every ms
   task holds one or two of these classes; the finished classes in each task are skipped (resumable).

4. Duration: about 1 hour for msfix, then about 1-2 hours for ms2.

## Retrieval

    cd ~/OMAR_z/Practical_Examples/omar_pfem/verification_agent && tar czf ~/msfix_results.tar.gz ms_runs/MS_D_*/*.json ms_runs/MS_H_*/*.json ms_runs/MS_X0*/*.json ms_runs/MS_X105_*/*.json && md5sum ~/msfix_results.tar.gz
