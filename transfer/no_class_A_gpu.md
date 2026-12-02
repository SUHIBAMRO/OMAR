# Job `no_class_A_gpu`: neural operators against verified FEM, step by step

Bundle md5: `aa98ecdb60a652f8222135dd1030a71e` (40 MB). Pre-registration
(`no_assessment_preregistration.json`) frozen before any data or training. The bundle unpacks into
its own folder `~/OMAR_no`, so it does not touch `~/OMAR`.

What the job does: torch-fem and TensorMesh on the 100 test samples at the coarse levels, then
DeepONet, FNO (masked grid) and Transolver, two seeds each, 400 epochs, then a compact summary.
Expected run time: about 2 to 6 hours.

1. **On your computer**, download (lands in Downloads):
   https://github.com/SUHIBAMRO/OMAR/raw/claude/claude-code-question-d307wp/transfer/no_class_A_gpu.tar.gz
2. **On your computer**, in a new PowerShell window:
   ```
   scp -O $HOME\Downloads\no_class_A_gpu.tar.gz gole3157@cslogin.tu-ilmenau.de:~/
   ```
3. **On the cluster**, one line at a time:
   ```
   md5sum ~/no_class_A_gpu.tar.gz
   ```
   It must print `aa98ecdb60a652f8222135dd1030a71e`. Then:
   ```
   mkdir -p ~/OMAR_no && tar xzf ~/no_class_A_gpu.tar.gz -C ~/OMAR_no && cd ~/OMAR_no/Practical_Examples
   ```
   ```
   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o no_class_A_gpu.%J.out -e no_class_A_gpu.%J.err < no_class_A_gpu_job.sh
   ```
4. **When `bjobs` no longer lists it**, paste everything this prints into the chat:
   ```
   cd ~/OMAR_no/Practical_Examples/omar_pfem/verification_agent && for f in cluster_jobs/no_class_A_result.json; do echo "=== $(basename $f) $(md5sum < $f | cut -c1-32)"; cat $f; echo; echo "=== end"; done
   ```
   If the job stopped early, paste the last 40 lines of `no_class_A_gpu.<job number>.err` instead.
