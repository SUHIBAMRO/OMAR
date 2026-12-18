# Retrieving the results of film2 (3725148) and generated_classes (3725149)

Prepared 18 Dec 2026. Manual steps on the cluster, one at a time. Nothing is submitted automatically.

## 1. Check the jobs

    bjobs

Continue only when neither job is listed.

## 2. Check how generated_classes ended

    cd ~/OMAR_z/Practical_Examples; grep -E "Successfully completed|TERM_|Exited with" generated_classes.3725149.out; grep -E "FAILED|no verified reference" generated_classes.3725149.out

If it shows `TERM_RUNLIMIT`, resubmit. It resumes: pilot.json, test.npz and qoi files already present are skipped.

    bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o generated_classes.%J.out -e generated_classes.%J.err < generated_classes_job.sh

## 3. Compact output and one archive

Run this as one line:

    cd ~/OMAR_z/Practical_Examples && conda activate omar && python -m omar_pfem.verification_agent.no_zoo compact > ~/res_Z.txt 2>&1; tar czf ~/round_ZM_results.tar.gz omar_pfem/verification_agent/no_runs/X0*_generated omar_pfem/verification_agent/no_zoo_runs/final --exclude='*_pred.npz'; ls -la ~/res_Z.txt ~/round_ZM_results.tar.gz; md5sum ~/round_ZM_results.tar.gz

The archive contains:

- For every generated class: pilot.json, test.npz, manifest.json and qoi_fem_coarse.json.
  test.npz is needed locally for the CPU timing of round M.
- All operator final results (without the prediction arrays). They include the per-test-sample QoIs, which the CRASHTRAL-style statistics need: bootstrap intervals, paired win rates, worst third.

## 4. Download (PowerShell on the laptop)

    scp -O gole3157@cslogin.tu-ilmenau.de:~/res_Z.txt $HOME\Downloads\
    scp -O gole3157@cslogin.tu-ilmenau.de:~/round_ZM_results.tar.gz $HOME\Downloads\

Then upload both files in the chat.

## 5. Local processing (done by Claude)

1. Score round Z with all groups:

       python -m omar_pfem.verification_agent.no_zoo_score res_Z.txt

   This gives Z6 including the best attention-based architecture (transolver_film), and the exploratory coarse-data and learning-curve results.

2. Unpack the archive under Practical_Examples, then run round M:

       python -m omar_pfem.verification_agent.knowledge_score

   It does the CPU timing of the generated classes (about 1 min per class), builds the memory, runs the sequential experiment and scores M1-M5.

3. Update the report and the email draft.
