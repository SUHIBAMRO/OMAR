# Jobs for the revision of CAS-D-26-02380, step by step

Bundle `revision_2026_12.tar.gz`, md5 `4de8d4c3b6f3431ac53a9e6c0d7cae16`. It unpacks into its own folder `~/OMAR_rev` and touches no
other folder. The three jobs use the existing checkpoints and reference solutions in `/scratch/gole3157/pfem_run` and
write only into new subfolders there (`revision_2026_12`, `ab_ps`). They can run at the same time.

| Job | What it computes | Training | Expected time |
|---|---|---|---|
| `revision_b3_gpu_job.sh` | Reviewer 4 comment 7 (operator on the 6,840-element mesh against the 43,400 and 950,400 references, with timing), comment 3 (groove stress maps), plan D.2 (element-wise von Mises comparison), plan C.16 (efficient 2D CPU baseline, six cases) | none | about 2 to 6 h |
| `revision_ab_ps_B1_job.sh` | B1 x Arruda-Boyce with the plane-strain reduction of the 3D model (plan question 3): 1,000 samples, then training with the paper's protocol | yes | about 3 to 5 h |
| `revision_ab_ps_B2_job.sh` | the same for B2 | yes | about 9 to 20 h; if it reaches 24 h, submit it again and it continues |

1. **On your computer**, download (lands in Downloads):
   https://github.com/SUHIBAMRO/OMAR/raw/claude/claude-code-question-d307wp/transfer/revision_2026_12.tar.gz
2. **On your computer**, in PowerShell (not in the cluster window):
   ```
   scp -O $HOME\Downloads\revision_2026_12.tar.gz gole3157@cslogin.tu-ilmenau.de:~/
   ```
3. **On the cluster**, one line at a time:
   ```
   md5sum ~/revision_2026_12.tar.gz
   ```
   It must print `4de8d4c3b6f3431ac53a9e6c0d7cae16`. Then:
   ```
   mkdir -p ~/OMAR_rev && tar xzf ~/revision_2026_12.tar.gz -C ~/OMAR_rev && cd ~/OMAR_rev/Practical_Examples && ls
   ```
   Check that the reference caches are there (the job still works without them, it only takes longer):
   ```
   ls -la /scratch/gole3157/pfem_run/*.cache.pt
   ```
   Then the three jobs, one line at a time:
   ```
   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=120000]" -n 8 -W 24:00 -o revision_b3.%J.out -e revision_b3.%J.err < revision_b3_gpu_job.sh
   ```
   ```
   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" -n 8 -W 24:00 -o revision_ab_ps_B1.%J.out -e revision_ab_ps_B1.%J.err < revision_ab_ps_B1_job.sh
   ```
   ```
   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" -n 8 -W 24:00 -o revision_ab_ps_B2.%J.out -e revision_ab_ps_B2.%J.err < revision_ab_ps_B2_job.sh
   ```
4. **When `bjobs` no longer lists them**, paste everything this prints into the chat:
   ```
   conda activate omar && cd ~/OMAR_rev/Practical_Examples && python -m omar_pfem.revision_compact /scratch/gole3157/pfem_run/revision_2026_12 /scratch/gole3157/pfem_run/revision_2026_12/efficient_cpu_fem.json /scratch/gole3157/pfem_run/ab_ps/B1_arruda_boyce_ps /scratch/gole3157/pfem_run/ab_ps/B2_arruda_boyce_ps
   ```
   If a job stopped early, paste the last 40 lines of its `.err` file instead (for example `tail -40 revision_b3.<job number>.err`).
5. **The figures** (groove stress maps). On the cluster:
   ```
   cd /scratch/gole3157/pfem_run/revision_2026_12 && tar czf ~/revision_results.tar.gz common.json results_*.json efficient_cpu_fem.json figures maps.npz && ls -la ~/revision_results.tar.gz
   ```
   Then on your computer, in PowerShell:
   ```
   scp -O gole3157@cslogin.tu-ilmenau.de:~/revision_results.tar.gz $HOME\Downloads\
   ```
   and upload `revision_results.tar.gz` into the chat.
