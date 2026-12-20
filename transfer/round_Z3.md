# Round Z3 (20 Dec): neural operators in 3D, step by step

Bundle: `transfer/round_Z3.tar.gz`, md5 `253de9682e58ab088e08860a170ed6c3`. It contains:
- the code: no_zoo with a dimension switch, no_zoo3d, the 3D solver hook;
- the pre-registration;
- two job scripts.

| Job | What | Time |
|-----|------|------|
| z3data | 3 classes x 120 samples (P2 tetrahedra), CPU queue Batch24, 8 cores | a few hours |
| z3a, z3b | 5 architectures x 3 classes x 2 seeds (GPU), start automatically after z3data | up to about 12 h |

## Steps

1. Download `transfer/round_Z3.tar.gz` from GitHub.
2. Copy it to the cluster: `scp -O $HOME\Downloads\round_Z3.tar.gz gole3157@cslogin.tu-ilmenau.de:~/`
3. Check, unpack and submit all three jobs (one line):

       md5sum ~/round_Z3.tar.gz && cd ~/OMAR_z && tar xzf ~/round_Z3.tar.gz && cd Practical_Examples && bsub -J z3data -q Batch24 -R "span[hosts=1] rusage[mem=64000]" -n 8 -W 24:00 -o z3data.%J.out -e z3data.%J.err < z3data_job.sh && for g in a b; do GROUP=$g bsub -J z3$g -w "done(z3data)" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu91 makalu94 makalu96" -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o z3$g.%J.out -e z3$g.%J.err < z3_job.sh; done

## Results

`~/z3_compact_a.txt` and `~/z3_compact_b.txt`. Scoring:

    no_zoo3d_score z3_compact_a.txt z3_compact_b.txt
