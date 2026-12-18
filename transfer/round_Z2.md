# Round Z2 (18 Dec): CRASHTRAL baselines and model sizes, six cluster jobs

Pre-registration: `omar_pfem/verification_agent/no_zoo2_preregistration.json`, frozen before any run.

Bundle: `transfer/round_Z2.tar.gz`, md5 `44f95608773dfe1d4d619e2c682a39da`, 25 KB. It contains code and job scripts
only; the data are already in `~/OMAR_z`.

## The six jobs

| Job | What it runs |
|-----|--------------|
| z2_pp | Transolver++: tuning (8 trials x A, C, G), finals (2 seeds x 8 classes), learning curve on A |
| z2_t3 | Transolver-3: the same |
| z2_geo | GeoTransolver: the same |
| z2_mgnt | MeshGraphNet-Transformer: the same |
| z2_smart | SMART: the same |
| z2_size | Transolver-FiLM at width x2 and x4, seed 0, 8 classes |

All six are resumable: submitting a job again skips every finished run. They can run at the same time as the jobs
already running (film2, generated_classes). Unpacking replaces no_zoo.py; a job that is already running has its
code in memory and is not affected.

## Pre-flight checklist

- **Hardware:** BatchGPU, one exclusive GPU, 4 cores, 32 GB, 24 h. Each log prints the GPU name in its first line.
- **Resume:** every run writes its own result file and is skipped if that file exists.
- **Unique paths:** `no_zoo_runs/hpo/<arch>.json` and `no_zoo_runs/final/<class>/<arch>_l2_seed<s>[_M|_L].json`.
  There is no overlap with round Z files.
- **Same-node comparisons:**
  - Accuracy comparisons do not depend on the node.
  - Training-time comparisons between jobs DO depend on the node. They are reported with the GPU name and labelled as such.
- **Tested here (CPU, tiny epochs):** tuning, final, compact, scoring and statistics for transolver_pp, mgn_t, smart and the size runs. All five models were also trained for 40 epochs on 6 samples and learn.

## Steps (PowerShell, then the cluster)

1. Download the bundle from GitHub, branch `claude/claude-code-question-d307wp`, file `transfer/round_Z2.tar.gz`, to
   `Downloads`.

2. Copy it to the cluster:

       scp -O $HOME\Downloads\round_Z2.tar.gz gole3157@cslogin.tu-ilmenau.de:~/

3. On the cluster:

       md5sum ~/round_Z2.tar.gz

   It must print `44f95608773dfe1d4d619e2c682a39da`.

4. Unpack into `~/OMAR_z`:

       cd ~/OMAR_z && tar xzf ~/round_Z2.tar.gz && ls Practical_Examples/no_zoo_z2_*_job.sh

5. Submit all six (one line):

       cd ~/OMAR_z/Practical_Examples && for g in z2_pp z2_t3 z2_geo z2_mgnt z2_smart z2_size; do bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o no_zoo_$g.%J.out -e no_zoo_$g.%J.err < no_zoo_${g}_job.sh; done

6. Check with `bjobs`.

## When they are done

The results come back with `transfer/round_ZM_retrieve.md` (the same compact and archive also carry round Z2).
Locally:

    python -m omar_pfem.verification_agent.no_zoo2_score res_Z.txt
    python -m omar_pfem.verification_agent.no_zoo_crashtral
