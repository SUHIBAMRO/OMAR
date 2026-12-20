# Round K (20 Dec): one thousand generated classes on the CPU queue, step by step

Bundle: `transfer/round_K.tar.gz` (md5 in PROJECT_STATUS.md and below). It contains:
- the 1000 new class specifications X157-X1156;
- the pre-registration;
- the job script.

| Job | What | Time |
|-----|------|------|
| genk[1-200]%60 | 1000 classes, 5 per task, at most 60 tasks at a time, CPU queue Batch24 | about 1-3 h per class; about 1-2 days in total |

## Pre-flight

- **Queue:** Batch24 (CPU only; class generation uses no GPU). It was tested with the M2 completion and gmsh works there.
- **Fair use:** at most 60 tasks at a time (240 cores).
- **Resume:** per class. Each task stops at once with a message if gmsh cannot be imported.
- **Output:** `no_runs/X157_generated` ... `X1156_generated` (new).

## Steps

1. Download `transfer/round_K.tar.gz` from GitHub.
2. Copy it to the cluster: `scp -O $HOME\Downloads\round_K.tar.gz gole3157@cslogin.tu-ilmenau.de:~/`
3. Check, unpack and submit:

       md5sum ~/round_K.tar.gz && cd ~/OMAR_z && tar xzf ~/round_K.tar.gz && cd Practical_Examples && bsub -J "genk[1-200]%60" -q Batch24 -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o genk.%J.%I.out -e genk.%J.%I.err < generated_k_job.sh

## Results

JSON only:

    cd ~/OMAR_z/Practical_Examples && tar czf ~/round_K_results.tar.gz --exclude='*.npz' omar_pfem/verification_agent/no_runs/X{157..999}_generated omar_pfem/verification_agent/no_runs/X1{000..156}_generated
md5: `e0937afe145cec57eea5b09d003b614b`
