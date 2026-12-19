# Round W (19 Dec): NVIDIA Warp against the optimised solver, step by step

Bundle: `transfer/round_W.tar.gz`, md5 `0db0f48fcb7eb41c6a6ca8ce802d4e67`, 8 KB (code, job script, pre-registration).
It needs `fem_fast.py` and `fem_iter.py` from round SRM2; they are already in `~/OMAR_z`.

Warp itself is a 127 MB wheel, which is too large for GitHub. Download it from PyPI in the browser:

https://files.pythonhosted.org/packages/8b/f7/1a7c83d03a49a576b1a1656bc77c38979126b51a36a213e22f8004cc21dd/warp_lang-1.6.2-py3-none-manylinux2014_x86_64.whl

md5 `bc3247c0edecb9b8bde9c98437c4aa71`.

| Job | What | Time |
|-----|------|------|
| warp | 8 classes, levels 2-64, Warp assembly + Warp CG against cuDSS, same GPU | a few hours, at most 24 h |

## Pre-flight

- **Hardware:** BatchGPU, exclusive GPU, 4 cores, 32 GB. The log prints the GPU name and the Warp version.
- **Same node:** Warp and cuDSS run on the same GPU, sample by sample.
- **Resume:** finished class/level rows in `warp_runs/bench_<class>.json` are skipped on a restart.
- **Unique output paths:** `warp_runs/` (new) and `~/warp_compact.txt`.
- **Time cap:** 300 s per sample; higher levels of the class are then skipped.
- **Warp:** installed by the job from `~/warp_lang-...whl` if missing (no internet on the cluster).
- **Tested here (CPU):**
  - all 8 classes at level 8: difference to PARDISO 6e-8 to 4e-7 (float32 level, as expected);
  - benchmark, compact and scoring end-to-end (class G).

## Steps

1. Download `transfer/round_W.tar.gz` from GitHub (branch `claude/claude-code-question-d307wp`) and the Warp wheel (link above) to Downloads.
2. PowerShell (one line):

       scp -O $HOME\Downloads\round_W.tar.gz $HOME\Downloads\warp_lang-1.6.2-py3-none-manylinux2014_x86_64.whl gole3157@cslogin.tu-ilmenau.de:~/

3. Cluster: `md5sum ~/round_W.tar.gz ~/warp_lang-1.6.2-py3-none-manylinux2014_x86_64.whl`. It must print `0db0f48f...` and `bc3247c0...`.
4. `cd ~/OMAR_z && tar xzf ~/round_W.tar.gz && ls Practical_Examples/warp_job.sh`
5. Submit (one line):

       cd ~/OMAR_z/Practical_Examples && bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o warp.%J.out -e warp.%J.err < warp_job.sh

6. `bjobs`

## Results

`~/warp_compact.txt`, downloaded with `scp -O gole3157@cslogin.tu-ilmenau.de:~/warp_compact.txt $HOME\Downloads\` and uploaded in the chat. Scoring:

    python -m omar_pfem.verification_agent.warp_score warp_compact.txt
