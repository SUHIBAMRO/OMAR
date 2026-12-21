# Solver fix of 21 Dec and the re-run of the affected classes

Bundle: `transfer/fix_newton.tar.gz`, md5 `785908f86dbe7b23c83209d22fbf4c42`. It contains:
- `gpu_fem_assessment.py`: a load step must converge, with J > 0;
- `repilot.py`;
- `repilot_job.sh`.

## What was wrong

The 2D data solver accepted a load step that had not converged in 30 Newton iterations. Its caller only checked that the numbers were finite.

In round MA this made all 20 Mooney-Rivlin pilots fail the refinement criterion: a diverged level-64 field was compared with the converged level-32 field.

No stored FE sample was affected: all 4239 have J > 0. The neo-Hookean (M2) and Arruda-Boyce (MA) pilot failures are genuine: they still fail with the fix (J <= 0 at the singular corner at the largest load).

## What the job does

`repilot[1-5]` generates again only the classes whose pilot ended with "criterion not met": X090 (M2) and the 20 Mooney-Rivlin classes (MA). It also generates X134 (MA), which has no data. It runs on the CPU queue Batch24.

The running round K picks up the fixed solver for its remaining tasks. Its "criterion not met" classes are re-run in the same way after it finishes.

## Steps

1. Download `transfer/fix_newton.tar.gz` from GitHub.
2. Copy it to the cluster from PowerShell:

       scp -O $HOME\Downloads\fix_newton.tar.gz gole3157@cslogin.tu-ilmenau.de:~/

3. On the cluster (one line):

       md5sum ~/fix_newton.tar.gz && cd ~/OMAR_z && tar xzf ~/fix_newton.tar.gz && cd Practical_Examples && bsub -J "repilot[1-5]" -q Batch24 -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o repilot.%J.%I.out -e repilot.%J.%I.err < repilot_job.sh

## Results

JSON only:

    tar czf ~/round_fix_results.tar.gz --exclude='*.npz' omar_pfem/verification_agent/no_runs/X090_generated omar_pfem/verification_agent/no_runs/X1{17..56}_generated
