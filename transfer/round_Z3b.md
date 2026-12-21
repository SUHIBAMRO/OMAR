# Round Z3, second data submission (21 Dec): use `round_Z3b.tar.gz`

The first submission solved no sample of the five general-3D classes (C2-C6): general3d.py reads
general3d_preregistration.json when it is imported, and that file was not in the bundle. T1 is complete: data and
all 10 operator runs. No result is affected; nothing was scored.

Bundle: `transfer/round_Z3b.tar.gz`, md5 `a2b3cee8b8093f4a6f6657088f394d97`.

It holds every project file that the 3D data and training path opens. The list was recorded with an audit hook,
22 files. The bundle was tested in an empty folder: all six classes solved and trained from it alone.

## Steps

1. Download `transfer/round_Z3b.tar.gz` from GitHub.
2. Copy it to the cluster from PowerShell:

       scp -O $HOME\Downloads\round_Z3b.tar.gz gole3157@cslogin.tu-ilmenau.de:~/

3. On the cluster (one line). It removes the empty C2-C6 data folders, then resubmits the data job and tasks 2-6:

       md5sum ~/round_Z3b.tar.gz && cd ~/OMAR_z && tar xzf ~/round_Z3b.tar.gz && cd Practical_Examples && rm -rf omar_pfem/verification_agent/no_runs3d/C2_* omar_pfem/verification_agent/no_runs3d/C3_* omar_pfem/verification_agent/no_runs3d/C4_* omar_pfem/verification_agent/no_runs3d/C5_* omar_pfem/verification_agent/no_runs3d/C6_* && bsub -J z3data2 -q Batch24 -R "span[hosts=1] rusage[mem=64000]" -n 8 -W 24:00 -o z3data2.%J.out -e z3data2.%J.err < z3data_job.sh && bsub -J "z3[2-6]" -w "done(z3data2)" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu91 makalu94 makalu96" -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o z3.%J.%I.out -e z3.%J.%I.err < z3_job.sh
