# Round Z3 (20 Dec): neural operators in 3D, 6 different classes, step by step

Bundle: `transfer/round_Z3.tar.gz`, md5 `c180d87fe0944f9db86fc80006ba9cfd`. It contains:
- the code: no_zoo with a dimension switch, no_zoo3d, general3d with the rotation and pressure conditions, the 3D solver hook;
- the pre-registration;
- the verification record;
- two job scripts.

The classes:
- T1: extruded plate with a hole;
- C2: cube with a spherical cavity;
- C3: twisted cuboid;
- C4: hollow sphere under internal pressure;
- C5: grooved shaft;
- C6: L-bracket held at a bolt hole.

C2, C3 and C4 are the 3D examples of Samaniego, ..., Rabczuk (CMAME 2020).

| Job | What | Time |
|-----|------|------|
| z3data | 6 classes x 120 samples, CPU queue Batch24, 8 cores | a few hours |
| z3[1-6] | one class per task: 5 architectures x 2 seeds on the same GPU; starts after z3data | about 6-12 h per task |

## Pre-flight (the lessons of the earlier rounds)

- **Queues and nodes:** the CPU data go on Batch24 (gmsh works there). The GPU tasks run only on makalu85/91/94/96, where gmsh's libGLU exists. Each job stops at once if gmsh cannot be imported.
- **Same node:** all architectures of a class run in one task. The log prints the host and the GPU.
- **Resume:** per class and split (data) and per run (operators).
- **Unique output paths:**
  - `no_runs3d/<class>` (new);
  - `no_zoo3d_runs/<class>` (new);
  - `~/z3_compact_<i>.txt`;
  - `~/z3data_manifests.txt`.
- **Verified here** (`no_zoo3d_verification.json`):
  - rotation condition: exact rigid rotation, 1e-11;
  - pressure condition: against the exact radial solution, 7e-4 / 8e-5 / 2e-5;
  - MMS of the 3D solver unchanged;
  - 2D operators unchanged;
  - tet10 operators equal to scikit-fem;
  - end-to-end test of all six classes with all five architectures.

## Steps

1. Download `transfer/round_Z3.tar.gz` from GitHub (branch `claude/claude-code-question-d307wp`).
2. Copy it to the cluster from PowerShell:

       scp -O $HOME\Downloads\round_Z3.tar.gz gole3157@cslogin.tu-ilmenau.de:~/

3. On the cluster, check, unpack and submit both jobs (one line):

       md5sum ~/round_Z3.tar.gz && cd ~/OMAR_z && tar xzf ~/round_Z3.tar.gz && cd Practical_Examples && bsub -J z3data -q Batch24 -R "span[hosts=1] rusage[mem=64000]" -n 8 -W 24:00 -o z3data.%J.out -e z3data.%J.err < z3data_job.sh && bsub -J "z3[1-6]" -w "done(z3data)" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu91 makalu94 makalu96" -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o z3.%J.%I.out -e z3.%J.%I.err < z3_job.sh

## Results

`~/z3_compact_1.txt` ... `~/z3_compact_6.txt` and `~/z3data_manifests.txt`. Scoring:

    no_zoo3d_score z3_compact_*.txt
