# Job `no_platform_EF_gpu`: neural operators and GPU FEM on platform classes E and F, step by step

Two archives (one would exceed GitHub's 100 MB file limit); both unpack into the same folder `~/OMAR_ef`,
so they touch none of the other folders.

| file | md5 | size |
|---|---|---|
| `no_platform_EF_gpu_1.tar.gz` (code, job, classes B, C, D test data, class E) | `4ae5ca2088eeb1676ee6c2304ffcb0a3` | 78 MB |
| `no_platform_EF_gpu_2.tar.gz` (class F) | `5a31a24d1b741ede87ed44b7b6a024bf` | 25 MB |

Pre-registration (`no_platform_EF_preregistration.json`) frozen before any training on these classes.

What the job does: torch-fem (corrected) and TensorMesh on the test samples of B, C and D at the coarse
levels; then, for the plate with a rotated square hole (E) and the bar with a V-notch (F), the same GPU FEM,
DeepONet, FNO and Transolver (two seeds each, 400 epochs); finally a compact summary in the `.out` file.
It can run at the same time as the other jobs.

1. **On your computer**, download both (they land in Downloads):
   https://github.com/SUHIBAMRO/OMAR/raw/claude/claude-code-question-d307wp/transfer/no_platform_EF_gpu_1.tar.gz
   https://github.com/SUHIBAMRO/OMAR/raw/claude/claude-code-question-d307wp/transfer/no_platform_EF_gpu_2.tar.gz
2. **On your computer**, in PowerShell (not in the cluster window):
   ```
   scp -O $HOME\Downloads\no_platform_EF_gpu_1.tar.gz $HOME\Downloads\no_platform_EF_gpu_2.tar.gz gole3157@cslogin.tu-ilmenau.de:~/
   ```
3. **On the cluster**, one line at a time:
   ```
   md5sum ~/no_platform_EF_gpu_1.tar.gz ~/no_platform_EF_gpu_2.tar.gz
   ```
   It must print the two md5 values of the table. Then:
   ```
   mkdir -p ~/OMAR_ef && tar xzf ~/no_platform_EF_gpu_1.tar.gz -C ~/OMAR_ef && tar xzf ~/no_platform_EF_gpu_2.tar.gz -C ~/OMAR_ef && cd ~/OMAR_ef/Practical_Examples && ls
   ```
   ```
   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o no_platform_EF.%J.out -e no_platform_EF.%J.err < no_platform_EF_gpu_job.sh
   ```
4. **When `bjobs` no longer lists it**, paste everything this prints into the chat:
   ```
   cd ~/OMAR_ef/Practical_Examples && conda activate omar && python -m omar_pfem.verification_agent.no_platform_compact
   ```
   If the job stopped early, paste the last 40 lines of `no_platform_EF.<job number>.err` instead.
