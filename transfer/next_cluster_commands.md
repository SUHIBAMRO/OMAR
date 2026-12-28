# Next cluster commands (28 Dec 2026), in order

Run in the portal desktop terminal (Ctrl+Shift+V to paste). Steps 1, 2 and 4 only read. Step 3 submits a job: Omar decides.

1. Status (read-only):
   cd ~/OMAR_z/Practical_Examples; bash ~/go.sh status; bjobs -w | head -20; tail -n 6 ggh.3743403.out 2>/dev/null

2. Precheck of the 10 nb elements killed in the LSF event of 27 Dec 12:58 (read-only; must end with READY):
   cd ~/OMAR_z/Practical_Examples && [ "$(md5sum nb_job.sh | cut -c1-8)" = "4b40dd9c" ] && ~/miniconda3/envs/omar/bin/python -c 'import json,glob,os; from omar_pfem.verification_agent import round_nb as N; exec("def ok(f):\n try:\n  json.load(open(f)); return 1\n except Exception:\n  return 0"); don,film=N.lists(); C=[(t,c) for t in (58,59,61,62,63,84,121,166,170,188) for c in don[t-1::N.GPU_TASKS]]; [print(t,c,"bench" if os.path.exists(N.OUT+"/"+c+"/bench.json") else "nobench",str(len(glob.glob(N.OUT+"/final/"+c+"/*_n*.json")))+"/"+str(len(N.units(c)))) for t,c in C]; B=[f.split("nb_runs/")[1] for t,c in C for f in glob.glob(N.OUT+"/"+c+"/*.json")+glob.glob(N.OUT+"/final/"+c+"/*.json") if not ok(f)]; print("BAD:",B if B else "none"); raise SystemExit(1 if B else 0)' && echo "READY" || echo "STOP: nothing submitted"

3. Resubmission of those 10 elements (ONLY after step 2 printed READY and Omar agreed; resumable, finished units are skipped):
   cd ~/OMAR_z/Practical_Examples && bsub -J "nb[58,59,61-63,84,121,166,170,188]" -gpu "num=1:mode=exclusive_process" -q BatchGPU -Q "EXCLUDE(3)" -R "select[hname!=makalu85 && hname!=makalu94] span[hosts=1] rusage[mem=48000]" -n 4 -W 24:00 -o nb.%J.%I.out -e nb.%J.%I.err < nb_job.sh

4. When GGH 3743403 is done (go.sh status shows ggh ok=1): bash ~/go.sh fetch, then download ~/results_latest.tar.gz
   (portal: HPC Workspace > Data > Files, or DCV file transfer) and give it to Claude.
