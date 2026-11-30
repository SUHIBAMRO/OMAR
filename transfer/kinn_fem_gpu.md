# Job `kinn_fem_gpu`: KINN against GPU FEM, step by step

Bundle md5: `32fcbc6e62962710540881fc28b5ff43` (14 MB). Pre-registration frozen before any GPU run.

0. **On the cluster, first** (once): check that the GPU libraries exist in the environment:
   ```
   conda activate omar && python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"; pip list 2>/dev/null | grep -i -E "torch|fem|tensormesh|sla|scikit|pypardiso|meshio|gmsh|cupy"
   ```
   Paste the output into the chat. If torch-fem, tensormesh-fem or torch-sla are missing, the
   chat side prepares the wheels to upload (the cluster has no internet).
1. **On your computer**, download (lands in Downloads):
   https://github.com/SUHIBAMRO/OMAR/raw/claude/claude-code-question-d307wp/transfer/kinn_fem_gpu.tar.gz
2. **On your computer**, in a new PowerShell window:
   ```
   scp -O $HOME\Downloads\kinn_fem_gpu.tar.gz gole3157@cslogin.tu-ilmenau.de:~/
   ```
3. **On the cluster**, one line at a time:
   ```
   md5sum ~/kinn_fem_gpu.tar.gz
   ```
   It must print `32fcbc6e62962710540881fc28b5ff43`. Then:
   ```
   cd ~/OMAR && tar xzf ~/kinn_fem_gpu.tar.gz && cd Practical_Examples
   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=64000]" -n 8 -W 24:00 -o kinn_fem_gpu.%J.out -e kinn_fem_gpu.%J.err < kinn_fem_gpu_job.sh
   ```
4. **When `bjobs` no longer lists it**, paste everything this prints into the chat:
   ```
   cd ~/OMAR/Practical_Examples/omar_pfem/verification_agent && for f in cluster_jobs/kinn_fem_result.json; do echo "=== $(basename $f) $(md5sum < $f | cut -c1-32)"; cat $f; echo; echo "=== end"; done
   ```
   If the job stopped early, paste the last 40 lines of `kinn_fem_gpu.<job number>.err` instead.
