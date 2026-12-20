# Round MA (20 Dec): Mooney-Rivlin and Arruda-Boyce classes on the platform, step by step

Bundle: `transfer/round_MA.tar.gz`, md5 `6fabf7f7ea8473910b89ab8f5d697661`, 70 KB (code, 40 new class specifications
X117-X156, pre-registration, job script). No new data or wheels needed.

| Job | What | Time |
|-----|------|------|
| genma[1-20] | 40 MR/AB classes, 2 per task: pilot, 10 test samples, coarse-FEM QoIs, CPU timing, then the material effect (2 samples re-solved with neo-Hookean) | a few hours per task, at most 24 h |

## Pre-flight

- **Hardware:** BatchGPU, 4 cores, 32 GB. Restricted to the nodes where gmsh works (makalu85/91/94/96). The job stops at once with a message if gmsh cannot be imported.
- **Resume:** per class; a restarted task skips finished classes.
- **Unique output paths:** `no_runs/X117_generated` ... `X156_generated` (new).
- **Running jobs:** unpacking while Warp (3729252) and the M2 completion (3729270) run is safe. The neo-Hookean path is unchanged to round-off (stored X001 samples re-solved to 4e-16).
- **Tested here:**
  - material self-check: stress, tangent and moduli;
  - MMS on the class-G geometry: MR and AB PASS; NH PASS on the reference domain as before;
  - data path for all three materials;
  - pilot of X117 (Arruda-Boyce) running locally without errors.

## Steps

1. Download `transfer/round_MA.tar.gz` from GitHub (branch `claude/claude-code-question-d307wp`) to Downloads.
2. PowerShell: `scp -O $HOME\Downloads\round_MA.tar.gz gole3157@cslogin.tu-ilmenau.de:~/`
3. Cluster: `md5sum ~/round_MA.tar.gz` must print `6fabf7f7ea8473910b89ab8f5d697661`.
4. Unpack and submit (one line):

       cd ~/OMAR_z && tar xzf ~/round_MA.tar.gz && cd Practical_Examples && bsub -J "genma[1-20]" -m "makalu85 makalu91 makalu94 makalu96" -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o genma.%J.%I.out -e genma.%J.%I.err < generated_ma_job.sh

5. `bjobs`

## Results

Run in `~/OMAR_z/Practical_Examples`. JSON files only; the large test.npz files stay on the cluster:

    tar czf ~/round_MA_results.tar.gz --exclude='*.npz' omar_pfem/verification_agent/no_runs/X1{17..56}_generated

Download it with `scp -O` and upload it in the chat. Scoring:
- `knowledge build`;
- then `knowledge.experiment_m2(first_new=117, last=156, out_name="knowledge_experiment_ma.json")`;
- then `knowledge_ma_score`.
