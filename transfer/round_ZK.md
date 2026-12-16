# Jobs of 16 Dec: rounds Z, K and F (programme of Professor Rabczuk's reply of 5 Dec), step by step

Six jobs, all in one folder `~/OMAR_z`. They can run at the same time. Each one is resumable: if a job stops (time limit, error), submitting it again continues where it stopped.

| Job | What it does | Expected time (A100) |
| --- | --- | --- |
| `no_zoo_don` | DeepONet variants: tuning, 8 classes x 2 seeds, H1-loss variant, learning curve, coarse training data | 4-8 h |
| `no_zoo_tra` | Transolver and Transolver with global conditioning | 12-18 h |
| `no_zoo_lg` | LNO and GNOT | 10-16 h |
| `no_zoo_mgn` | MeshGraphNet | 8-14 h |
| `kinn_accel` | KINN: optimisers, integration, early stopping, shallow networks | about 12 h |
| `fem_fast` | the optimised FEM solver against scikit-fem, torch-fem and TensorMesh | 3-6 h |

Files to download (code bundle + data parts): see the md5 list at the end. The steps are given one at a time in the chat.

## md5 of the bundles (16 Dec, 13:35)

```
5a20122b96fd42a97a48ec4fa3a4802f  round_ZK_code.tar.gz
be51f7d692b8cdc26baa9a84568d4b8a  round_ZK_data_1.tar.gz
c6f34a39eaff3e4355373c923971fceb  round_ZK_data_2.tar.gz
8c17abbd9615e8b1b7a09adec272e2db  round_ZK_data_3.tar.gz
3dd4051db98984e6d6a26e22a42cea12  round_ZK_data_4.tar.gz
3c6997c939c334f02f0f87a34e408123  round_ZK_data_5.tar.gz
19667b6318c4c0451b4c12d93b9c666b  round_ZK_data_6.tar.gz
```

## Steps

1. Download the seven files (links in the chat) into Downloads.
2. PowerShell: `scp -O $HOME\Downloads\round_ZK_*.tar.gz gole3157@cslogin.tu-ilmenau.de:~/`
3. Cluster: `md5sum ~/round_ZK_*.tar.gz` (compare with the list above)
4. Cluster: `mkdir -p ~/OMAR_z && for f in ~/round_ZK_*.tar.gz; do tar xzf $f -C ~/OMAR_z; done && cd ~/OMAR_z/Practical_Examples && ls`
5. Cluster, six submissions (one line each):
```
bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o no_zoo_don.%J.out -e no_zoo_don.%J.err < no_zoo_don_job.sh
bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o no_zoo_tra.%J.out -e no_zoo_tra.%J.err < no_zoo_tra_job.sh
bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o no_zoo_lg.%J.out -e no_zoo_lg.%J.err < no_zoo_lg_job.sh
bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o no_zoo_mgn.%J.out -e no_zoo_mgn.%J.err < no_zoo_mgn_job.sh
bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o kinn_accel.%J.out -e kinn_accel.%J.err < kinn_accel_job.sh
bsub -gpu "num=1:mode=exclusive_process" -q BatchGPU -R "span[hosts=1] rusage[mem=32000]" -n 4 -W 24:00 -o fem_fast.%J.out -e fem_fast.%J.err < fem_fast_job.sh
```
6. When `bjobs` lists none of them, paste the output of:
```
conda activate omar && cd ~/OMAR_z/Practical_Examples && python -m omar_pfem.verification_agent.no_zoo compact && python -m omar_pfem.verification_agent.kinn_accel compact && python -m omar_pfem.verification_agent.fem_fast compact
```
If a job stopped early (time limit), submit the same line again: it continues where it stopped.
