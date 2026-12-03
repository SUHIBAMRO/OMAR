# Job `element_study_gpu`: element choice on the GPU, step by step

Bundle md5: `cb5119614466fc4f4cb8e7c0462e2174` (0.5 MB). Pre-registration
(`element_study_gpu_preregistration.json`) frozen before any GPU run. The bundle unpacks into its own
folder `~/OMAR_el`. It can run at the same time as the other jobs. Expected run time: under 2 hours.

1. **On your computer**, download (lands in Downloads):
   https://github.com/SUHIBAMRO/OMAR/raw/claude/claude-code-question-d307wp/transfer/element_study_gpu.tar.gz
2. **On your computer**, in PowerShell (not in the cluster window):
   ```
   scp -O $HOME\Downloads\element_study_gpu.tar.gz gole3157@cslogin.tu-ilmenau.de:~/
   ```
3. **On the cluster**, one line at a time:
   ```
   md5sum ~/element_study_gpu.tar.gz
   ```
   It must print `cb5119614466fc4f4cb8e7c0462e2174`. Then:
   ```
   mkdir -p ~/OMAR_el && tar xzf ~/element_study_gpu.tar.gz -C ~/OMAR_el && cd ~/OMAR_el/Practical_Examples && ls
   ```
   ```
   bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 12:00 -o element_study_gpu.%J.out -e element_study_gpu.%J.err < element_study_gpu_job.sh
   ```
4. **When `bjobs` no longer lists it**, run (in the environment `omar`) and paste the output:
   ```
   conda activate omar && cd ~/OMAR_el/Practical_Examples/omar_pfem/verification_agent && md5sum cluster_jobs/element_study_gpu_result.json && python -c "import json;d=json.load(open('cluster_jobs/element_study_gpu_result.json'));[print(r['problem'],r['element'],r['n'],r['impl'],r.get('n_dof'),'%.4g'%r['seconds'] if 'seconds' in r else r.get('failed'),'%.4g'%r['rel_err'].get('strain_energy',-1) if 'rel_err' in r else '') for r in d['rows']]"
   ```
