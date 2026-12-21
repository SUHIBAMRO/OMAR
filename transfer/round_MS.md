# Round MS: manufactured solutions as exact references for FEM vs neural operators (21 Dec)

Professor Rabczuk asked for "a decent number of adequate MMS solutions for FEM versus NO" on the added classes.

This round covers 24 MMS classes: the 12 base geometries (8 hand-made and 4 generated), each with two families of
manufactured fields:
- smooth fields;
- fields with a steep layer at the rate-limiting corner.

For every class, the reference-level FEM, the coarse FEM levels 2 to 8 and two neural operators (DeepONet and
Transolver-FiLM, two seeds each) are compared with the exact solution. The pre-registration was frozen at
15:58 UTC, before any data.

The solver was checked before the pre-registration was frozen:
- it is identical to the production MMS path (relative difference 0.0);
- its rates are the theoretical ones (L2 3.1, H1 2.07).

Bundle: `transfer/round_MS.tar.gz`, md5 `5cd65a631a32d8f253b841bce9de2ad3`. It contains only new files:
- `round_ms.py`;
- `ms_preregistration.json`;
- `ms_verification.json`;
- `ms_data_job.sh`;
- `ms_job.sh`.

Every other file the job uses is already on the cluster, identical to the repository. The running jobs are not
affected.

## Steps

1. Download `transfer/round_MS.tar.gz` from GitHub:
   https://github.com/suhibamro/omar/raw/claude/claude-code-question-d307wp/transfer/round_MS.tar.gz
2. Copy it to the cluster from PowerShell:

       scp -O $HOME\Downloads\round_MS.tar.gz gole3157@cslogin.tu-ilmenau.de:~/

3. On the cluster (one line):

       md5sum ~/round_MS.tar.gz && cd ~/OMAR_z && tar xzf ~/round_MS.tar.gz && cd Practical_Examples && bsub -J msdata -q Batch72 -R "span[hosts=1] rusage[mem=48000]" -n 8 -W 72:00 -o msdata.%J.out -e msdata.%J.err < ms_data_job.sh && bsub -J "ms[1-6]" -w "done(msdata)" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu91 makalu94 makalu96" -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o ms.%J.%I.out -e ms.%J.%I.err < ms_job.sh

## Expected times

- **Data:** about 2 to 3 hours with 8 workers.
- **GPU:** about 2.5 hours per task once it starts.

## Retrieval (when `bjobs` shows no ms job)

    cd ~/OMAR_z/Practical_Examples/omar_pfem/verification_agent && tar czf ~/round_MS_results.tar.gz ms_runs/*/*.json && md5sum ~/round_MS_results.tar.gz
