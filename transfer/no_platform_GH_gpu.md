# Job `no_platform_GH_gpu`: neural operators and GPU FEM on platform classes G and H, step by step

Bundle md5: `9b3e2949d4296904a2c6cbb7a6cbe19d` (33 MB). Pre-registrations (`no_platform_GH_preregistration.json`,
`method_choice_GH_predictions.json`) frozen before any training on these classes. The bundle unpacks into its own
folder `~/OMAR_gh`, so it touches none of the other folders.

What the job does, for the stepped plate (G) and the cantilever with a hole under end shear (H): torch-fem and
TensorMesh on the 25 test samples at the coarse levels, then DeepONet, FNO and Transolver (two seeds each, 400
epochs), then a compact summary in the `.out` file. It can run at the same time as the other jobs.

1. **On your computer**, download (lands in Downloads):
   https://github.com/SUHIBAMRO/OMAR/raw/claude/claude-code-question-d307wp/transfer/no_platform_GH_gpu.tar.gz
2. **On your computer**, in PowerShell (not in the cluster window):
   ```
   scp -O $HOME\Downloads\no_platform_GH_gpu.tar.gz gole3157@cslogin.tu-ilmenau.de:~/
   ```
3. **On the cluster**, one line at a time:
   ```
   md5sum ~/no_platform_GH_gpu.tar.gz
   ```
   It must print `9b3e2949d4296904a2c6cbb7a6cbe19d`. Then:
   ```
   mkdir -p ~/OMAR_gh && tar xzf ~/no_platform_GH_gpu.tar.gz -C ~/OMAR_gh && cd ~/OMAR_gh/Practical_Examples && ls
   ```
   ```
   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o no_platform_GH.%J.out -e no_platform_GH.%J.err < no_platform_GH_gpu_job.sh
   ```
4. **When `bjobs` no longer lists it**, paste everything this prints into the chat:
   ```
   conda activate omar && cd ~/OMAR_gh/Practical_Examples && python -m omar_pfem.verification_agent.no_platform_compact
   ```
   If the job stopped early, paste the last 40 lines of `no_platform_GH.<job number>.err` instead.
