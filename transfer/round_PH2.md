# Round PH, rerun of tasks 1-2 (classes B and D, physics and hybrid modes)

What happened: 8 of the 32 PH runs (physics and hybrid modes of B_nh_cook and D_nh_two_holes) stopped with
"rebuilt mesh differs from the stored sample". The same regeneration matches exactly on the login node and locally
(identical code, data and libraries, checked with ph_diag.py), so the regeneration inside the GPU jobs is not
reliable. Fix (23 Dec, recorded as an amendment in phys_preregistration.json, before any PH result was seen): the
physics loss is built on the STORED mesh of every sample (no gmsh), nodes and elements are checked to be identical,
and every label must be an equilibrium of its discretisation (|R|/|f| <= 1e-6). Nothing else changes.

Bundle: round_PH2.tar.gz (gpu_fem_assessment.py, round_phys.py, phys_preregistration.json). gpu_fem_assessment.level
behaves exactly as before (tested); the waiting NB jobs are not affected.

Steps (PowerShell on the laptop, then the cluster):
1. Download the bundle and check its md5 (value in the chat).
2. scp -O $HOME\Downloads\round_PH2.tar.gz gole3157@cslogin.tu-ilmenau.de:~/
3. ssh gole3157@cslogin.tu-ilmenau.de "cd ~/OMAR_z && tar xzf ~/round_PH2.tar.gz && md5sum Practical_Examples/omar_pfem/verification_agent/round_phys.py"
4. (after Omar's OK) submit tasks 1-2 only; the finished runs are skipped automatically:
   cd ~/OMAR_z/Practical_Examples
   bsub -J "ph[1-2]" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu91 makalu94 makalu96" -R "span[hosts=1] rusage[mem=48000]" -n 4 -W 24:00 -o ph.%J.%I.out -e ph.%J.%I.err < ph_job.sh
Expected: about 1-2 GPU hours per task. Check: bash ~/go.sh status (the old ph files keep their 8 FAILED lines;
the new job id has its own files: grep -c '^FAILED' ph.<new id>.*.out must be 0).
