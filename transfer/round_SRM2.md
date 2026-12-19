# Rounds S, R and M2 (19 Dec): four cluster submissions, step by step

Bundle: `transfer/round_SRM2.tar.gz`, md5 `5d2d49b793d96f9cd873fd5186aec776`, 1.9 MB. It contains code, job scripts,
pre-registrations and a pyamg wheel; the data are already in `~/OMAR_z`.

| Job | What | Time |
|-----|------|------|
| fem_iter_AD, fem_iter_EH | Round S: 7 linear solvers (direct, CG-Jacobi, CG-AMG, GMRES-ILU), levels 4-128, classes A-D / E-H | up to ~24 h each |
| tm_repro | Round R: TensorMesh's batched Poisson claim, GPU and CPU | minutes |
| genm2[1-20] | Round M2: 100 new generated classes, a job array of 20 x 5 classes | up to 24 h each |

All are resumable.

## Pre-flight

- **Hardware:** BatchGPU, exclusive GPU, 4 cores, 32 GB. Each log prints the GPU name.
- **Same node:** all solvers of one class run in the same job. tm_repro measures GPU and CPU in one job.
- **Unique output paths:** `fem_iter_runs/bench_<class>.json`, `tm_repro_result.json`, `no_runs/X017_generated` ... `X116_generated`.
- **pyamg:** installed by the job from the bundled wheel if missing (the cluster has no internet).
- **Tested here:**
  - every solver agrees with PARDISO to 1e-12 (class C, levels 8 and 32, CPU);
  - benchmark, compact and scoring end-to-end (class G, CPU);
  - tm_repro on the CPU (3,017-node mesh, about 4,000 solves per second);
  - the class-generation path on a finished class.

## Steps

1. Download `transfer/round_SRM2.tar.gz` from GitHub (branch `claude/claude-code-question-d307wp`) to Downloads.
2. PowerShell: `scp -O $HOME\Downloads\round_SRM2.tar.gz gole3157@cslogin.tu-ilmenau.de:~/`
3. Cluster: `md5sum ~/round_SRM2.tar.gz`. It must print `5d2d49b793d96f9cd873fd5186aec776`.
4. `cd ~/OMAR_z && tar xzf ~/round_SRM2.tar.gz && ls Practical_Examples/fem_iter_*_job.sh Practical_Examples/tm_repro_job.sh Practical_Examples/generated_m2_job.sh wheels/`
5. Submit (one line):

       cd ~/OMAR_z/Practical_Examples && for j in fem_iter_AD fem_iter_EH; do bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o $j.%J.out -e $j.%J.err < ${j}_job.sh; done; bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 02:00 -o tm_repro.%J.out -e tm_repro.%J.err < tm_repro_job.sh; bsub -J "genm2[1-20]" -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o genm2.%J.%I.out -e genm2.%J.%I.err < generated_m2_job.sh

6. `bjobs`

## Results

- **Round R:** `~/tm_repro_result.json`
- **Round S:** `~/fem_iter_AD_compact.txt` and `~/fem_iter_EH_compact.txt`
- **Round M2:**

      tar czf ~/round_M2_results.tar.gz omar_pfem/verification_agent/no_runs/X0{17..99}_generated omar_pfem/verification_agent/no_runs/X1{00..16}_generated

  Run it in `~/OMAR_z/Practical_Examples`.

Download all of these with `scp -O` and upload them in the chat. Scoring:

    round_SRM2_score R
    round_SRM2_score S <compact>
    knowledge build, then knowledge.experiment_m2, then round_SRM2_score M2
