# Round PH: learning baselines on the same backbone (group standard V4, item 6), 22 Dec 2026

**What.** Data-only L2, data-only Sobolev (L2 + H1), physics-only and hybrid training of deeponet and
transolver_film on classes B, D, F and G, same configuration, split (100 training samples) and budget (400
epochs, seed 0). Physics loss = the discrete potential energy of the P2 FE model on each sample's reference mesh
(fem_fast's energy, barrier for det F < 0.05); physics-only uses no labels. Pre-registration
`phys_preregistration.json` (frozen 2026-12-22T19:32 UTC; PH1-PH4). This closes the last open item of the V4
minimum bar that needs new runs.

**Checks before the freeze.** Rebuilt meshes match the stored samples; the FEM label is an equilibrium of the
energy (|R|/|f| <= 1.4e-11); perturbations raise the energy.

**Clean-room test (passed).** Code byte-identical (class D, CPU, 2 epochs): all 8 runs (2 architectures x 4 modes)
with full QoIs, score runs, 0 FAILED. `no_zoo.py` gets an optional extra-loss hook (default off: the loss is
numerically identical), so the queued nb and v4 jobs are not affected when this bundle is unpacked.

## Steps (bundle `transfer/round_PH.tar.gz`, md5 6865b376ef53070a16567b2b6acece2c)

1. On the laptop (PowerShell):

       Invoke-WebRequest https://github.com/suhibamro/omar/raw/claude/claude-code-question-d307wp/transfer/round_PH.tar.gz -OutFile $HOME\Downloads\round_PH.tar.gz; scp -O $HOME\Downloads\round_PH.tar.gz gole3157@cslogin.tu-ilmenau.de:~/

2. On the cluster (ssh in, one line):

       cd ~ && echo '6865b376ef53070a16567b2b6acece2c  round_PH.tar.gz' | md5sum -c && cd ~/OMAR_z && tar xzf ~/round_PH.tar.gz && cd Practical_Examples && bsub -J "ph[1-4]" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu91 makalu94 makalu96" -R "span[hosts=1] rusage[mem=48000]" -n 4 -W 24:00 -o ph.%J.%I.out -e ph.%J.%I.err < ph_job.sh

   Expected: `round_PH.tar.gz: OK` and 1 "Job <...> is submitted". About 2 GPU hours per task.

## Checks and retrieval

`bash ~/go.sh status` (add `ph` to the prefixes: done in the go.sh on GitHub) and, when finished,
`cd ~/OMAR_z/Practical_Examples/omar_pfem/verification_agent && tar czf ~/round_PH_results.tar.gz phys_runs/*/*.json && md5sum ~/round_PH_results.tar.gz`.
