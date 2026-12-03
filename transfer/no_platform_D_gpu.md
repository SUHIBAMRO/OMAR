# Job `no_platform_D_gpu`: neural operators and GPU FEM on platform class D, step by step

Bundle md5: `8b86cd5f7d23600fa0ac9de962864535` (19 MB). Pre-registration
(`no_platform_D_preregistration.json`) frozen before any training on these classes. The bundle
unpacks into its own folder `~/OMAR_d`, so it touches none of the other folders.

What the job does, for the plate with two holes (D): torch-fem and TensorMesh on the 25 test samples at the coarse levels, then DeepONet, FNO and Transolver, two seeds each, 400 epochs, then a compact summary. It can run at the same time as the other jobs.

1. **On your computer**, download (lands in Downloads):
   https://github.com/SUHIBAMRO/OMAR/raw/claude/claude-code-question-d307wp/transfer/no_platform_D_gpu.tar.gz
2. **On your computer**, in PowerShell (not in the cluster window):
   ```
   scp -O $HOME\Downloads\no_platform_D_gpu.tar.gz gole3157@cslogin.tu-ilmenau.de:~/
   ```
3. **On the cluster**, one line at a time:
   ```
   md5sum ~/no_platform_D_gpu.tar.gz
   ```
   It must print `8b86cd5f7d23600fa0ac9de962864535`. Then:
   ```
   mkdir -p ~/OMAR_d && tar xzf ~/no_platform_D_gpu.tar.gz -C ~/OMAR_d && cd ~/OMAR_d/Practical_Examples && ls
   ```
   ```
   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o no_platform_D.%J.out -e no_platform_D.%J.err < no_platform_D_gpu_job.sh
   ```
4. **When `bjobs` no longer lists it**, paste everything this prints into the chat:
   ```
   cd ~/OMAR_d/Practical_Examples/omar_pfem/verification_agent && for f in cluster_jobs/no_*_result.json; do echo "=== $(basename $f) $(md5sum < $f | cut -c1-32)"; cat $f; echo; echo "=== end"; done
   ```
   If the job stopped early, paste the last 40 lines of `no_platform_D.<job number>.err` instead.
