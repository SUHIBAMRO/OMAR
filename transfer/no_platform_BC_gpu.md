# Job `no_platform_BC_gpu`: neural operators and GPU FEM on platform classes B and C, step by step

Bundle md5: `e027c1bcd3adb3d8f60d52b2af6265c7` (49 MB). Pre-registration
(`no_platform_BC_preregistration.json`) frozen before any training on these classes. The bundle
unpacks into its own folder `~/OMAR_bc`, so it touches neither `~/OMAR` nor `~/OMAR_no`.

What the job does, for the L-bracket (C) and then the Cook-type panel (B): torch-fem and TensorMesh
on the 25 test samples at the coarse levels, then DeepONet, FNO and Transolver, two seeds each,
400 epochs, then a compact summary per class. It can run at the same time as job 3441127.

1. **On your computer**, download (lands in Downloads):
   https://github.com/SUHIBAMRO/OMAR/raw/claude/claude-code-question-d307wp/transfer/no_platform_BC_gpu.tar.gz
2. **On your computer**, in PowerShell (not in the cluster window):
   ```
   scp -O $HOME\Downloads\no_platform_BC_gpu.tar.gz gole3157@cslogin.tu-ilmenau.de:~/
   ```
3. **On the cluster**, one line at a time:
   ```
   md5sum ~/no_platform_BC_gpu.tar.gz
   ```
   It must print `e027c1bcd3adb3d8f60d52b2af6265c7`. Then:
   ```
   mkdir -p ~/OMAR_bc && tar xzf ~/no_platform_BC_gpu.tar.gz -C ~/OMAR_bc && cd ~/OMAR_bc/Practical_Examples && ls
   ```
   ```
   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o no_platform_BC.%J.out -e no_platform_BC.%J.err < no_platform_BC_gpu_job.sh
   ```
4. **When `bjobs` no longer lists it**, paste everything this prints into the chat:
   ```
   cd ~/OMAR_bc/Practical_Examples/omar_pfem/verification_agent && for f in cluster_jobs/no_*_result.json; do echo "=== $(basename $f) $(md5sum < $f | cut -c1-32)"; cat $f; echo; echo "=== end"; done
   ```
   If the job stopped early, paste the last 40 lines of `no_platform_BC.<job number>.err` instead.
