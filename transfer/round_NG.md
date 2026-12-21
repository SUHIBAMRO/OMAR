# Round NG: neural operators on 24 generated classes, with complete costs (21 Dec)

Professor Rabczuk asked for the platform comparison at matched accuracy, with data generation, training,
inference and break-even. Until now this existed only for the 8 hand-made classes.

This round covers 24 generated classes, drawn at random from the 832 verified neo-Hookean classes. The list is
frozen in `ng_preregistration.json` (10:57 UTC, before any data of this round). For each class it:

- generates 100 training samples;
- times the optimised FEM on the same GPU;
- trains DeepONet and Transolver-FiLM (2 seeds each);
- evaluates all QoIs;
- computes the break-even.

Bundle: `transfer/round_NG.tar.gz`, md5 `bd8ac9016ea75149827e70b38bf7076a`. It contains only new files:
- `round_ng.py`;
- `ng_preregistration.json`;
- `ng_data_job.sh`;
- `ng_job.sh`.

Every other file the job uses is already on the cluster, identical to the repository. This was checked against
the earlier bundles. The jobs that are running now are not affected.

Pre-flight checklist:
- **Hardware:** data on Batch72 (8 cores, one thread per process); GPU jobs on the four nodes with gmsh's libGLU.
- **Resume:** finished classes and runs are skipped.
- **Output paths:** unique (`ng_runs/<class>/`, `~/ng_compact_<i>.txt`).
- **Memory and time:** 48 GB and 72 h for the data job; 32 GB and 24 h per GPU task.
- **Same-node comparisons:** the FEM timing runs on the same GPU as the training of the same class.
- **Device line:** the first log line of every GPU task names the host and the GPU.

## Steps

1. Download `transfer/round_NG.tar.gz` from GitHub.
2. Copy it to the cluster from PowerShell:

       scp -O $HOME\Downloads\round_NG.tar.gz gole3157@cslogin.tu-ilmenau.de:~/

3. On the cluster (one line):

       md5sum ~/round_NG.tar.gz && cd ~/OMAR_z && tar xzf ~/round_NG.tar.gz && cd Practical_Examples && bsub -J ngdata -q Batch72 -R "span[hosts=1] rusage[mem=48000]" -n 8 -W 72:00 -o ngdata.%J.out -e ngdata.%J.err < ng_data_job.sh && bsub -J "ng[1-6]" -w "done(ngdata)" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu91 makalu94 makalu96" -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o ng.%J.%I.out -e ng.%J.%I.err < ng_job.sh

## Expected times

- **Data:** about 25,000 CPU seconds in total, so about 1 h with 8 workers.
- **GPU:** about 45 min per class (four classes per task), so about 3–4 h per task once it starts.

## Retrieval (when `bjobs` shows no ng job)

    cd ~/OMAR_z/Practical_Examples/omar_pfem/verification_agent && tar czf ~/round_NG_results.tar.gz ng_runs $(python -c "import json; print(' '.join('no_zoo_runs/final/'+c+'/*_l2h1_seed?.json' for c in json.load(open('ng_preregistration.json'))['classes']))") && md5sum ~/round_NG_results.tar.gz

Then, from PowerShell:

    scp -O gole3157@cslogin.tu-ilmenau.de:~/round_NG_results.tar.gz $HOME\Downloads\

Upload the archive in the chat.
