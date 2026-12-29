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

## Step 2 (needs Omar's OK; command finalised from the step-1 output)
Same job script (md5 of nb_job.sh 4b40dd9c, guarded), same options as 3735878/3921364, makalu85/94/95 excluded and the
40 GB hosts excluded by name (`<40GB hosts>` from `lshosts -gpu`). The job is resumable: finished units are skipped,
so nb[182] runs only X957 DeepONet n=1000 (DeepONet n=500 took 1,117 s on this class; n=1000 well under the 24 h limit).

    cd ~/OMAR_z/Practical_Examples && [ "$(md5sum nb_job.sh | cut -c1-8)" = "4b40dd9c" ] && bsub -J "nb[<RERUN LIST>]" -gpu "num=1:mode=exclusive_process" -q BatchGPU -Q "EXCLUDE(3)" -R "select[hname!=makalu85 && hname!=makalu94 && hname!=makalu95 && <hname!=each 40GB host>] span[hosts=1] rusage[mem=48000]" -n 4 -W 24:00 -o nb.%J.%I.out -e nb.%J.%I.err < nb_job.sh || echo "STOP: nothing submitted"

Units missing for another reason than GPU memory (see the element's nb.<job>.<i>.err) are judged before they are
added to the list.
