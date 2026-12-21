# Move the CPU jobs to Batch72 (21 Dec)

Round K lost 82 classes because Batch24 limits a job to 24 CPU hours in total, over all cores together
(TERM_CPULIMIT). A 4-core job therefore gets about 6 hours, and an 8-core job about 3.

Batch72 allows 72 CPU hours and 80 hours of run time. The jobs now also run one thread per process.

Bundle: `transfer/fix_queue.tar.gz`, md5 `0866dece6d8a2fac052a2c51f4fdc789`. It contains:
- `repilot.py`: it now also finishes interrupted classes;
- `repilot_job.sh`: X017-X1156 in 57 blocks of 20;
- `z3data_job.sh`: on Batch72.

## Steps

1. Download `transfer/fix_queue.tar.gz` from GitHub.
2. Copy it to the cluster from PowerShell:

       scp -O $HOME\Downloads\fix_queue.tar.gz gole3157@cslogin.tu-ilmenau.de:~/

3. On the cluster (one line). It stops the three jobs at risk, unpacks the bundle and resubmits:

       bkill 3730868 3730918 3730919; md5sum ~/fix_queue.tar.gz && cd ~/OMAR_z && tar xzf ~/fix_queue.tar.gz && cd Practical_Examples && bsub -J "repilot2[1-57]%30" -q Batch72 -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 72:00 -o repilot2.%J.%I.out -e repilot2.%J.%I.err < repilot_job.sh && bsub -J z3data3 -q Batch72 -R "span[hosts=1] rusage[mem=64000]" -n 8 -W 72:00 -o z3data3.%J.out -e z3data3.%J.err < z3data_job.sh && bsub -J "z3[2-6]" -w "done(z3data3)" -gpu "num=1:mode=exclusive_process" -q BatchGPU -m "makalu85 makalu91 makalu94 makalu96" -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o z3.%J.%I.out -e z3.%J.%I.err < z3_job.sh

Everything resumes. Finished classes, splits and runs are skipped. The repilot blocks redo what the killed tasks
were doing.
