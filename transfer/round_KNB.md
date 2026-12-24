# Round KNB + host-free job scripts (24 Dec 2026)

Why: the HPC centre (Henning Schwanbeck, 24 Dec) asked us not to name hosts in job scripts. Our GPU jobs used
`-m "makalu85 makalu91 makalu94 makalu96"` because gmsh cannot load libGLU.so.1 on some GPU nodes (round W failed on
makalu95 on 20 Dec). NB (FEM bench) and VB (exact-field evaluation, `geometry2d.make`) need gmsh on the GPU node;
BS does not. New scripts: no host list. A precheck (`import gmsh` + CUDA available) exits with code 3 on an unusable
node, and `bsub -Q "EXCLUDE(3)"` makes LSF requeue that task on another host instead of training with silently
failing parts. Also: the memory experiment of round NB (pre-registered: knowledge build +
`experiment_m2(first_new=1157, last=6156, out_name='knowledge_experiment_nb.json')`) moves to a CPU job, because the
local machine restarts while idle and lost two runs.

Bundle: `transfer/round_KNB.tar.gz` at commit `9fb8337186b6dfa5231b5f224fdeadffa119d19e`

| file | md5 |
|---|---|
| round_KNB.tar.gz | 31f202170608a672cfc9ad8d34507966 |
| go.sh | 6a101adecd66bad4f970f6379de824d2 |
| round_knb.py | 05ed5e7594a9a3dcf37113d247c60eb7 |
| knowledge.py | e5a117b55528a85919052a65a9baa657 (the cluster has d335f858: older lessons text, no `_FV` speed-up cache; decisions identical) |
| knb_job.sh | d06bc55fb89c8e25de308ece55e53f80 |
| nb_job.sh | 4b40dd9ccca6722828a0ecc5ebaa66a4 |
| vb_job.sh | 1b14f012b275fde97fbce6187841fb53 |

## Steps

0. Cluster shell, read-only: `cat $(which batch.1gpu)` ; `bjobs -A` ; `bjobs -r -w` (wrapper options; which NB/VB
   elements run and which wait).
1. PowerShell:
   `Invoke-WebRequest https://github.com/suhibamro/omar/raw/9fb8337186b6dfa5231b5f224fdeadffa119d19e/transfer/round_KNB.tar.gz -OutFile $HOME\Downloads\round_KNB.tar.gz`
   `Invoke-WebRequest https://github.com/suhibamro/omar/raw/9fb8337186b6dfa5231b5f224fdeadffa119d19e/transfer/go.sh -OutFile $HOME\Downloads\go.sh`
   `(Get-FileHash $HOME\Downloads\round_KNB.tar.gz -Algorithm MD5).Hash` -> 31F202170608A672CFC9AD8D34507966
   `(Get-FileHash $HOME\Downloads\go.sh -Algorithm MD5).Hash` -> 6A101ADECD66BAD4F970F6379DE824D2
   `scp -O $HOME\Downloads\round_KNB.tar.gz $HOME\Downloads\go.sh gole3157@cslogin.tu-ilmenau.de:~/`
2. Cluster: `cd ~/OMAR_z && tar xzf ~/round_KNB.tar.gz && md5sum Practical_Examples/omar_pfem/verification_agent/round_knb.py ~/go.sh`
   -> 05ed5e75..., 6a101ade...
3. (after Omar's OK) `cd ~/OMAR_z/Practical_Examples && bsub -J knb -q Batch72 -Q "EXCLUDE(3)" -R "span[hosts=1] rusage[mem=16000]" -n 8 -W 72:00 -o knb.%J.out -e knb.%J.err < knb_job.sh`
   Expected in knb.<id>.out after a minute: `host ...; 5000 classes with data, of them 4082 in X1157-X6156`, then
   `features: ... N/5000` lines; at the end `experiment ... s: 4082 classes, 48984 decisions` and `DONE`.
4. (after Omar's OK, from the bjobs output of step 0) pending NB/VB elements still carry the host list. Replace only
   the PENDING ones: `bkill "<nb id>[<first pending>-200]"`, `bkill <vb id>`; resubmit with the lines in nb_job.sh /
   vb_job.sh (no `-w`, the data jobs are done; NB index range = the killed range). Resumable: finished units are
   skipped. Running elements are not touched.

## Tested locally (isolated copy of the tree, same entry points)
- `python -m omar_pfem.verification_agent.round_knb run --max-classes 40 --last 1180 --tag smoke`: 17 classes, 204
  decisions; output JSON and knowledge base byte-identical to the original serial `knowledge.build()` +
  `experiment_m2` on the same classes; second run: "ALREADY DONE", no work.
- `knb_job.sh` through bash at full scale: 5000 classes with data, 4082 new (= the count of 24 Dec); features at
  0.27 s/class with 4 workers; killed after 750 classes and restarted: "750 cached, 4250 to compute".
- Precheck: nb/vb scripts exit 3 without CUDA, knb exits 3 with gmsh made unimportable.
- Experiment time measured with the unchanged code: 0.36 s/class (50 classes held), 0.52 s/class (160 held) ->
  about 4-20 h for 4,082 classes; Batch72 with 72 h.

## Not testable here, and how it is guarded
- The GPU success path of the new nb/vb scripts (no GPU here): the python command lines are unchanged from the
  submitted versions.
- LSF's `-Q "EXCLUDE(3)"` requeue: if LSF does not requeue, the task ends with exit 3 and go.sh status shows
  `PRECHECK_FAILED=n`; resubmit those indices.
- The cluster tree: round_knb stops if the number of new classes with data is not 4082, if any feature fails, if
  the cached features differ from a serial computation, or if the experiment counts differ from the classes.
- The content of `batch.1gpu` (step 0); the bsub options may need to follow it.
