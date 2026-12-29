# Round NB: rerun of the units that did not finish (prepared 29 Dec 2026, nothing submitted)

## Why
* nb[182] (job 3735878) ended with "JOB nb 182 DONE", but its class X957 lacks `deeponet_n1000.json`:
  `torch.OutOfMemoryError` on an A100-SXM4-40GB (39.47 GiB in use, 37.20 GiB by PyTorch).
* X957 is the second-largest NB mesh (15,583 nodes on the test meshes, 363 classes measured). The only larger class
  (X104, 17,979 nodes) ran on an A100 80GB; the largest that finished DeepONet n=1000 on a 40 GB card had 14,781 nodes
  (X213, A100-PCIE-40GB); X738 (15,358 nodes) finished on an L40S (48 GB). So the rerun needs a card with > 40 GB.
  (Correction of the first note of 29 Dec, which judged "not a size problem" from the reference level alone.)
* Of the classes still without DeepONet n=1000, only X646 (task 84, in job 3921364) could be as large: its mesh size,
  predicted from the level-8 FEM size (ratio 3.2-6.1 on 312 level-32 classes), is 8,700-16,500 nodes (median 13,100).
* GPU models seen by NB (bench.json, 369 classes): A100 80GB PCIe 152, A100-SXM4-40GB 84, L40S 51, H100 NVL 34,
  A100-PCIE-40GB 28, A100-SXM4-80GB 12, A40 8. Hosts known: makalu81 A100 80GB PCIe, makalu84 A100 SXM4 40GB,
  makalu91 A100 PCIe 40GB, makalu94 A100 SXM4 80GB (excluded: no CUDA). The other hosts' models are not recorded.

## Step 1 (read-only, any time; best after NB has ended)
In the DCV terminal (one line):

    source ~/miniconda3/etc/profile.d/conda.sh && conda activate omar && cd ~/OMAR_z/Practical_Examples && python -c 'import json,os,glob,re;from omar_pfem.verification_agent import round_nb as N;don,film=N.lists();F=os.path.join(N.OUT,"final");ok=lambda p:os.path.exists(p) and open(p).read().rstrip().endswith("}") and bool(json.loads(open(p).read()));st=lambda p:"" if ok(p) else ("(CORRUPT)" if os.path.exists(p) else "");U=lambda c:[os.path.join(N.OUT,c,"bench.json")]+[os.path.join(F,c,a+"_n"+str(n)+".json") for a,n in N.units(c)];done={int(m.group(1)) for p in glob.glob("nb.*.*.out") for m in re.finditer(r"JOB nb (\d+) DONE rc=0",open(p,errors="replace").read())};T=range(1,N.GPU_TASKS+1);miss={t:[c.split("_")[0]+":"+os.path.basename(p)[:-5]+st(p) for c in don[t-1::N.GPU_TASKS] for p in U(c) if not ok(p)] for t in T};inc=[t for t in T if miss[t] and t in done];run=[t for t in T if t not in done];bad=[u for t in T for u in miss[t] if "CORRUPT" in u];[print("DONE BUT INCOMPLETE nb[%d]: %s"%(t," ".join(miss[t]))) for t in inc];print("units missing in elements not done yet:",sum(len(miss[t]) for t in run));print("elements done: %d of %d; not done: %d %s"%(len(done&set(T)),len(T),len(run),run));print("CORRUPT FILES:",bad or "none");print("RERUN LIST:",",".join(map(str,inc)) or "none")'

Expected output (shape): one line `DONE BUT INCOMPLETE nb[i]: <class>:<unit> ...` per finished element with a missing unit
(today at least `nb[182]: X957:deeponet_n1000`), then `units missing in elements not done yet: <k>`,
`elements done: <d> of 200; not done: <r> [...]`, `CORRUPT FILES: none`, `RERUN LIST: <list or none>`.
A unit marked `(CORRUPT)` is a file cut off during writing: the job would crash on it, so it must be deleted before a
rerun (Omar's OK; the file name is `nb_runs/final/<class>_generated/<unit>.json` or `nb_runs/<class>_generated/bench.json`).

Then (read-only) the GPU model of each host:

    lshosts -gpu 2>&1 | head -120

Tested locally (29 Dec): the python line on an isolated tree with all 200 elements marked done and one truncated result
file -> the truncated file was listed as CORRUPT, the missing units as expected; it runs under `bash -H` (history
expansion on: the line contains no "!"). `lshosts -gpu` could not be tested here (no LSF); it only reads.

## Step 1 result, 29 Dec 10:38 cluster time (Omar, makalu54)
`DONE BUT INCOMPLETE nb[182]: X957:deeponet_n1000`; units missing in elements not done yet: 196; elements done 155 of
200, not done 45; CORRUPT FILES: none; RERUN LIST: 182.
Of the 45 "not done", elements 1-10 and 12-17 (16) are COMPLETE in the data fetched at 09:56 (0 missing units) but no
nb.*.*.out holds their "JOB nb <i> DONE rc=0" line (cause unknown; go.sh counted 167 "Successfully completed" at
09:56, 12 more than 155). Harmless: they need nothing. The other 29 are still running or pending (196 missing units on
the cluster against 217 in the fetch: 21 finished since). Because the DONE line can be missing, the FINAL rerun list
is taken by units, not by DONE lines: when `bjobs -A` shows no nb job left, every element with a missing unit.

## lshosts -gpu, 29 Dec 10:40 (Omar): gpu_model is "--" on every compute host; gpu_factor = compute capability
* 8.0 (A100, 40 or 80 GB): makalu80 (2), 81 (2), 82 (1), 83 (4), 84 (4), 85 (3), 86 (4), 87 (4), 90 GPU 0, 91 (2), 92 (2),
  94 (4). Known: 81 = A100 80GB PCIe, 84 = A100 SXM4 40GB, 91 = A100 PCIe 40GB, 94 = A100 SXM4 80GB (no CUDA, excluded).
* 8.6: makalu48, 57 (1 each), 90 GPU 1 (A40 48 GB seen 8 times in NB; which host unknown).
* 8.9: makalu97 (2) = L40S 48 GB (the only 8.9 host; NB saw L40S 51 times; GGH pretrained there).
* 9.0: makalu95 (2, libGLU missing: excluded), 96, 98, 99 (2 each) = H100 NVL 94 GB (NB saw it 34 times).
* 10.0: makalu100 (8 GPUs, B200 class): never used by NB, torch kernels for it untested -> not used.
* 12.0: makalu52, 53 (1 each), and Quadro cards on the DCV desktop nodes 49-62: never used by NB.
* gmem does not filter by physical GPU memory here (24 Dec, bhosts -gpu MRSV), so the only safe filter is by host.
* Element 1's log: nb.3733284.1.out (the first NB submission) ends with "JOB nb 1 DONE" without "rc=" (older script) and
  "Successfully completed." -> elements 1-10, 12-17 ran in job 3733284; nothing is missing.

## Step 2 for nb[182]: SUBMITTED 29 Dec 10:48 as job 4023003 (Omar)
Only hosts with certainly >= 80 GB: makalu81 (A100 80GB) and makalu96/98/99 (H100 NVL), 7 GPUs. The HPC centre asked
not to name hosts; this names four, for one job element, because no other filter is reliable. Guards: md5 of nb_job.sh
and `bhosts` must list exactly these 4 hosts, else "STOP: nothing submitted".

    cd ~/OMAR_z/Practical_Examples && [ "$(md5sum nb_job.sh | cut -c1-8)" = "4b40dd9c" ] && [ "$(bhosts -w -R "select[hname==makalu81 || hname==makalu96 || hname==makalu98 || hname==makalu99]" 2>/dev/null | tail -n +2 | wc -l)" = "4" ] && bsub -J "nb[182]" -gpu "num=1:mode=exclusive_process" -q BatchGPU -Q "EXCLUDE(3)" -R "select[hname==makalu81 || hname==makalu96 || hname==makalu98 || hname==makalu99] span[hosts=1] rusage[mem=48000]" -n 4 -W 24:00 -o nb.%J.%I.out -e nb.%J.%I.err < nb_job.sh || echo "STOP: nothing submitted"

Expected: `Job <id> is submitted to queue <BatchGPU>.` Dry run (29 Dec, stub bsub/bhosts, bash -H): arguments intact, stdin
md5 4b40dd9c; one host missing -> STOP; changed nb_job.sh -> STOP.
What the element does: bench(X323), bench(X957) recompute their reference solves (minutes) but write nothing (all rows
exist, round_ng.bench dumps only new rows, so the FEM timings of the first run stay); the 9 finished units load their
JSON and are skipped; X957 DeepONet n=1000 trains (n=500 took 1,117 s on an A100 40GB). Wall well under 24 h.
After it ends: step 1 again (expect RERUN LIST none for 182) and the .out header names the host.

## Later, when no nb job is left: other elements with missing units
Run step 1 again; take every element with a missing unit (by units, not DONE lines) and read its nb.<job>.<i>.err:
* GPU out of memory -> the four-host command above with the new index list;
* killed / node failure (no Python error) -> the original options with the makalu85/94/95 exclusion:

    cd ~/OMAR_z/Practical_Examples && [ "$(md5sum nb_job.sh | cut -c1-8)" = "4b40dd9c" ] && bsub -J "nb[<LIST>]" -gpu "num=1:mode=exclusive_process" -q BatchGPU -Q "EXCLUDE(3)" -R "select[hname!=makalu85 && hname!=makalu94 && hname!=makalu95] span[hosts=1] rusage[mem=48000]" -n 4 -W 24:00 -o nb.%J.%I.out -e nb.%J.%I.err < nb_job.sh || echo "STOP: nothing submitted"

* any other Python error -> diagnosed first, not resubmitted blindly.

## 30 Dec ~00:06 cluster time: four ghost elements on one host (42, 43, 46, 47)
`bjobs -o "jobindex stat exec_host start_time run_time cpu_used mem" 3735878` (Omar): all four RUN on 4*makalu83 since
26 Dec 11:42-12:22, run time ~303,800 s = 84 h (limit 24 h is not enforced), CPU_USED "-", MEM 0.7 MB or "-": LSF cannot
reach the host. Not one unit written in 3.5 days (step 1: their 50 units = all of them missing). Their 8 classes are small:
level-8 FEM nodes 680-1,177 (X069 686, X517 766, X071 680, X520 1,010, X074 897, X527 699, X075 875 (ref level 16),
X531 1,177 (ref level 16)) against X213 1,240 (largest that finished DeepONet n=1000 on a 40 GB card) and X957 1,393 ->
any NB GPU fits. Expected wall: nb[42] ~10 h (two FiLM classes, p90), the others ~5-6 h; < 24 h.
Commands (Omar's OK; each on its own):
1. `bkill "3735878[42,43,46,47]"`
2. `bjobs -o "jobindex stat" 3735878` -> expect EXIT/DONE or "not found". If they still show RUN, ZOMBI or UNKWN after
   2 minutes (host unreachable): `bkill -r "3735878[42,43,46,47]"` (removes them from LSF without the host).
3. `[ "$(md5sum nb_job.sh | cut -c1-8)" = "4b40dd9c" ] && bsub -J "nb[42,43,46,47]" -gpu "num=1:mode=exclusive_process" -q BatchGPU -Q "EXCLUDE(3)" -R "select[hname!=makalu83 && hname!=makalu85 && hname!=makalu94 && hname!=makalu95] span[hosts=1] rusage[mem=48000]" -n 4 -W 24:00 -o nb.%J.%I.out -e nb.%J.%I.err < nb_job.sh || echo "STOP: nothing submitted"`
   Dry run (stub bsub, bash -i -H): arguments intact, stdin md5 4b40dd9c; changed nb_job.sh -> STOP.
4. `bjobs -A -w <new id>` -> NJOBS 4. DONE 30 Dec 00:05-00:14: killed (EXIT, no -r needed), resubmitted as job 4099339. After they end: step 1 again (expect not done = only the 16 old ones, RERUN LIST none),
   then go.sh fetch.
